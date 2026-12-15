//! Spatial 6D Plücker algebra, kinematics, RNEA, CRBA, ABA, and analytical RNEA/ABA derivatives
//! for serial articulated chains (Featherstone 2008; Carpentier & Mansard 2018).

use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Maximum degrees of freedom supported in fixed-stack serial rigid-body chains.
pub const MAX_DOF: usize = 8;

/// Built-in kinematic/dynamic chain presets selectable by name.
pub const CHAIN_PRESETS: &[&str] = &["Custom JSON", "Planar 2R", "3R Spatial", "6R Articulated"];

/// Single-DOF joint type in a serial chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum JointType {
    /// Revolute joint rotating about `axis` [rad].
    Revolute,
    /// Prismatic joint translating along `axis` [m].
    Prismatic,
}

impl JointType {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "r" | "rev" | "revolute" | "hinge" => Ok(JointType::Revolute),
            "p" | "pris" | "prismatic" | "slider" => Ok(JointType::Prismatic),
            other => Err(format!("unknown joint type '{other}' (expected 'R'/'revolute' or 'P'/'prismatic')")),
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            JointType::Revolute => "rad",
            JointType::Prismatic => "m",
        }
    }

    pub fn vel_unit(self) -> &'static str {
        match self {
            JointType::Revolute => "rad/s",
            JointType::Prismatic => "m/s",
        }
    }

    pub fn effort_unit(self) -> &'static str {
        match self {
            JointType::Revolute => "N·m",
            JointType::Prismatic => "N",
        }
    }
}

/// Specification of one joint and its attached distal rigid link.
#[derive(Clone, Debug, PartialEq)]
pub struct JointSpec {
    pub name: String,
    pub joint_type: JointType,
    /// Unit joint axis expressed in the joint frame.
    pub axis: [f64; 3],
    /// Fixed rotation from parent frame to zero-configuration joint frame.
    pub parent_to_joint_rot: [[f64; 3]; 3],
    /// Fixed translation from parent frame to joint origin, expressed in parent frame [m].
    pub parent_to_joint_pos: [f64; 3],
    /// Link mass [kg].
    pub mass: f64,
    /// Link center of mass expressed in the link frame [m].
    pub com: [f64; 3],
    /// Rotational inertia tensor about the link CoM, expressed in the link frame [kg·m²].
    pub inertia_com: [[f64; 3]; 3],
    /// Lower joint limit ([rad] or [m]).
    pub q_min: f64,
    /// Upper joint limit ([rad] or [m]).
    pub q_max: f64,
    /// Symmetric joint velocity magnitude limit ([rad/s] or [m/s]).
    pub qd_max: f64,
    /// Symmetric joint effort magnitude limit ([N·m] or [N]).
    pub tau_max: f64,
}

/// Compiled serial articulated chain with precomputed 6D spatial inertias.
#[derive(Clone, Debug, PartialEq)]
pub struct SerialChain {
    pub joints: Vec<JointSpec>,
    /// 6×6 spatial inertia $I_i$ of each link about its own joint frame origin.
    pub spatial_inertias: Vec<[[f64; 6]; 6]>,
    /// Fixed orientation of the tool center point (TCP) relative to the last link frame.
    pub tcp_rot: [[f64; 3]; 3],
    /// Fixed offset of the TCP in the last link frame [m].
    pub tcp_pos: [f64; 3],
    /// World gravity acceleration vector [m/s²] (default `[0, 0, -9.81]`).
    pub gravity: [f64; 3],
    /// Optional nominal / rest joint configuration ([rad] or [m]).
    pub q_nom: Vec<f64>,
}

/// Forward kinematics snapshot at configuration `q`.
#[derive(Clone, Debug)]
pub struct FkState {
    pub n_dof: usize,
    /// World orientation ${}^0 R_i$ of each link frame `0..n_dof`.
    pub r_world: [[[f64; 3]; 3]; MAX_DOF],
    /// World origin position ${}^0 \mathbf{p}_i$ of each link frame `0..n_dof` [m].
    pub p_world: [[f64; 3]; MAX_DOF],
    /// Motion coordinate transform ${}^i X_{\lambda(i)}$ from parent to link `i`.
    pub x_i_p: [[[f64; 6]; 6]; MAX_DOF],
    /// Joint motion subspace vector $S_i$ in link `i` frame.
    pub s_axis: [[f64; 6]; MAX_DOF],
    /// World orientation of the TCP frame.
    pub tcp_rot: [[f64; 3]; 3],
    /// World position of the TCP [m].
    pub tcp_pos: [f64; 3],
}

/// World-frame task Jacobian at the TCP origin: columns `0..n_dof` with `[linear(3); angular(3)]`
/// such that $\dot{\mathbf{x}} = [\mathbf{v}; \boldsymbol{\omega}] = J(q)\dot{q}$.
#[derive(Clone, Debug)]
pub struct TaskJacobian {
    pub n_dof: usize,
    /// Column `j` stores `[vx_j, vy_j, vz_j, wx_j, wy_j, wz_j]`.
    pub cols: [[f64; 6]; MAX_DOF],
}

/// Stack-allocated derivatives of RNEA inverse dynamics for `n <= MAX_DOF`.
#[derive(Clone, Debug)]
pub(crate) struct RneaDerivativesStack {
    pub dtau_dq: [[f64; MAX_DOF]; MAX_DOF],
    pub dtau_dqd: [[f64; MAX_DOF]; MAX_DOF],
    pub dtau_dqdd: [[f64; MAX_DOF]; MAX_DOF],
}

/// Stack-allocated derivatives of ABA forward dynamics for `n <= MAX_DOF`.
#[derive(Clone, Debug)]
pub(crate) struct AbaDerivativesStack {
    pub qdd: [f64; MAX_DOF],
    pub dqdd_dq: [[f64; MAX_DOF]; MAX_DOF],
    pub dqdd_dqd: [[f64; MAX_DOF]; MAX_DOF],
    pub dqdd_dtau: [[f64; MAX_DOF]; MAX_DOF],
}

/// Analytical partial derivatives of RNEA inverse dynamics $\tau = \mathrm{RNEA}(q, \dot{q}, \ddot{q})$
/// (Carpentier & Mansard 2018).
#[derive(Clone, Debug, PartialEq)]
pub struct RneaDerivatives {
    pub dtau_dq: Vec<Vec<f64>>,
    pub dtau_dqd: Vec<Vec<f64>>,
    pub dtau_dqdd: Vec<Vec<f64>>,
}

/// Analytical partial derivatives of ABA forward dynamics $\ddot{q} = \mathrm{ABA}(q, \dot{q}, \tau)$.
#[derive(Clone, Debug, PartialEq)]
pub struct AbaDerivatives {
    pub qdd: Vec<f64>,
    pub dqdd_dq: Vec<Vec<f64>>,
    pub dqdd_dqd: Vec<Vec<f64>>,
    pub dqdd_dtau: Vec<Vec<f64>>,
}

// ------------------------------------------------------------------------------------------------
// JSON schema for compact serial-chain specifications
// ------------------------------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum InertiaJson {
    Diag([f64; 3]),
    Mat([[f64; 3]; 3]),
}

#[derive(Debug, Deserialize)]
struct JointJson {
    #[serde(default)]
    name: Option<String>,
    #[serde(alias = "type", alias = "joint_type", default)]
    kind: Option<String>,
    #[serde(default)]
    axis: Option<[f64; 3]>,
    #[serde(alias = "pos", alias = "xyz", alias = "p", default)]
    pos: Option<[f64; 3]>,
    #[serde(default)]
    rpy: Option<[f64; 3]>,
    #[serde(default)]
    rot: Option<[[f64; 3]; 3]>,
    #[serde(alias = "m", default)]
    mass: Option<f64>,
    #[serde(alias = "c", default)]
    com: Option<[f64; 3]>,
    #[serde(alias = "inertia_diag", default)]
    inertia: Option<InertiaJson>,
    #[serde(default)]
    q_min: Option<f64>,
    #[serde(default)]
    q_max: Option<f64>,
    #[serde(default)]
    limits: Option<[f64; 2]>,
    #[serde(default)]
    qd_max: Option<f64>,
    #[serde(default)]
    tau_max: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct ChainJson {
    joints: Vec<JointJson>,
    #[serde(alias = "tcp_xyz", default)]
    tcp_pos: Option<[f64; 3]>,
    #[serde(default)]
    tcp_rpy: Option<[f64; 3]>,
    #[serde(default)]
    tcp_rot: Option<[[f64; 3]; 3]>,
    #[serde(default)]
    gravity: Option<[f64; 3]>,
    #[serde(alias = "q0", default)]
    q_nom: Option<Vec<f64>>,
}

// ------------------------------------------------------------------------------------------------
// 3D rotation and spatial 6D algebra primitives
// ------------------------------------------------------------------------------------------------

pub const I3: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

#[inline]
pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
pub fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn mat3_t(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

#[inline]
pub fn mat3_vec(a: [[f64; 3]; 3], x: [f64; 3]) -> [f64; 3] {
    [dot3(a[0], x), dot3(a[1], x), dot3(a[2], x)]
}

#[inline]
pub fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}

/// Skew-symmetric matrix $[\mathbf{v}]_\times$ such that $[\mathbf{v}]_\times \mathbf{w} = \mathbf{v} \times \mathbf{w}$.
#[inline]
pub fn skew(v: [f64; 3]) -> [[f64; 3]; 3] {
    [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
}

/// Rodrigues rotation matrix $\exp([\hat{\mathbf{a}}]_\times \theta) \in \mathrm{SO}(3)$.
pub fn rodrigues(axis: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
    let n = norm3(axis);
    if n < 1e-15 {
        return I3;
    }
    let a = scale3(axis, 1.0 / n);
    let k = skew(a);
    let k2 = mat3_mul(k, k);
    let (s, c) = angle.sin_cos();
    let one_m_c = 1.0 - c;
    let mut r = I3;
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] += s * k[i][j] + one_m_c * k2[i][j];
        }
    }
    r
}

/// Rotation vector $\mathbf{r} = \theta \hat{\mathbf{u}} \mapsto \exp([\mathbf{r}]_\times) \in \mathrm{SO}(3)$.
pub fn rotvec_to_rot(rv: [f64; 3]) -> [[f64; 3]; 3] {
    let theta = norm3(rv);
    if theta < 1e-15 {
        let k = skew(rv);
        let mut r = I3;
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] += k[i][j];
            }
        }
        return r;
    }
    rodrigues(scale3(rv, 1.0 / theta), theta)
}

/// Extrinsic XYZ / Cardan Z-Y-X rotation matrix $R = R_z(\text{yaw}) R_y(\text{pitch}) R_x(\text{roll})$
/// from `[roll, pitch, yaw]` [rad].
pub fn euler_xyz_to_rot(rpy: [f64; 3]) -> [[f64; 3]; 3] {
    let (sx, cx) = rpy[0].sin_cos();
    let (sy, cy) = rpy[1].sin_cos();
    let (sz, cz) = rpy[2].sin_cos();
    [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ]
}

/// Extracts Cardan Z-Y-X `[roll, pitch, yaw]` [rad] from $R \in \mathrm{SO}(3)$.
pub fn rot_to_euler_xyz(r: [[f64; 3]; 3]) -> [f64; 3] {
    let sy = (-r[2][0]).clamp(-1.0, 1.0);
    let pitch = sy.asin();
    if r[2][0].abs() < 1.0 - 1e-12 {
        let roll = r[2][1].atan2(r[2][2]);
        let yaw = r[1][0].atan2(r[0][0]);
        [roll, pitch, yaw]
    } else {
        let roll = 0.0;
        let yaw = (-r[0][1]).atan2(r[1][1]);
        [roll, pitch, yaw]
    }
}

/// Logarithmic map $\operatorname{vee}(\log(R)) \in \mathbb{R}^3$ [rad] on $\mathrm{SO}(3)$,
/// smoothly handling $\theta \to 0$ (Taylor expansion) and $\theta \to \pi$ ($R + I$ extraction).
pub fn so3_log(r: [[f64; 3]; 3]) -> [f64; 3] {
    let tr = (0.5 * (r[0][0] + r[1][1] + r[2][2] - 1.0)).clamp(-1.0, 1.0);
    let theta = tr.acos();
    let w_vee = [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]];
    if theta < 1e-7 {
        return scale3(w_vee, 0.5 + theta * theta / 12.0);
    }
    if theta < PI - 1e-4 {
        return scale3(w_vee, theta / (2.0 * theta.sin()));
    }
    let m = [
        [r[0][0] + 1.0, r[0][1], r[0][2]],
        [r[1][0], r[1][1] + 1.0, r[1][2]],
        [r[2][0], r[2][1], r[2][2] + 1.0],
    ];
    let mut best = [m[0][0], m[1][0], m[2][0]];
    let mut best_n = norm3(best);
    for col in 1..3 {
        let c = [m[0][col], m[1][col], m[2][col]];
        let cn = norm3(c);
        if cn > best_n {
            best = c;
            best_n = cn;
        }
    }
    if best_n < 1e-15 {
        return [theta, 0.0, 0.0];
    }
    let mut u = scale3(best, 1.0 / best_n);
    if dot3(u, w_vee) < 0.0 {
        u = scale3(u, -1.0);
    }
    scale3(u, theta)
}

#[inline]
pub fn dot6(a: [f64; 6], b: [f64; 6]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
}

#[inline]
pub fn add6(a: [f64; 6], b: [f64; 6]) -> [f64; 6] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3], a[4] + b[4], a[5] + b[5]]
}

#[inline]
pub fn sub6(a: [f64; 6], b: [f64; 6]) -> [f64; 6] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3], a[4] - b[4], a[5] - b[5]]
}

#[inline]
pub fn scale6(a: [f64; 6], s: f64) -> [f64; 6] {
    [a[0] * s, a[1] * s, a[2] * s, a[3] * s, a[4] * s, a[5] * s]
}

#[inline]
pub fn mat6_vec(m: &[[f64; 6]; 6], v: [f64; 6]) -> [f64; 6] {
    let mut out = [0.0; 6];
    for i in 0..6 {
        out[i] = dot6(m[i], v);
    }
    out
}

#[inline]
pub fn mat6_t_vec(m: &[[f64; 6]; 6], v: [f64; 6]) -> [f64; 6] {
    let mut out = [0.0; 6];
    for j in 0..6 {
        let mut s = 0.0;
        for i in 0..6 {
            s += m[i][j] * v[i];
        }
        out[j] = s;
    }
    out
}

#[inline]
pub fn mat6_mul(a: &[[f64; 6]; 6], b: &[[f64; 6]; 6]) -> [[f64; 6]; 6] {
    let mut c = [[0.0; 6]; 6];
    for i in 0..6 {
        for k in 0..6 {
            let aik = a[i][k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..6 {
                c[i][j] += aik * b[k][j];
            }
        }
    }
    c
}

#[inline]
pub fn mat6_t(a: &[[f64; 6]; 6]) -> [[f64; 6]; 6] {
    let mut t = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            t[j][i] = a[i][j];
        }
    }
    t
}

/// Spatial motion coordinate transform ${}^B X_A$ mapping a 6D motion vector from frame $A$ to
/// frame $B$, where $(R_{AB}, \mathbf{p}_{AB})$ is frame $B$'s pose expressed in $A$
/// (Featherstone 2008, Eq. 2.24).
pub fn spatial_xform_motion(r_ab: [[f64; 3]; 3], p_ab: [f64; 3]) -> [[f64; 6]; 6] {
    let rt = mat3_t(r_ab);
    let px = skew(p_ab);
    let r_px = mat3_mul(rt, px);
    let mut x = [[0.0; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            x[i][j] = rt[i][j];
            x[i + 3][j] = -r_px[i][j];
            x[i + 3][j + 3] = rt[i][j];
        }
    }
    x
}

/// Inverse spatial motion coordinate transform ${}^A X_B = ({}^B X_A)^{-1}$ mapping from frame $B$
/// to frame $A$ (Featherstone 2008, Eq. 2.25).
pub fn spatial_xform_inv_motion(r_ab: [[f64; 3]; 3], p_ab: [f64; 3]) -> [[f64; 6]; 6] {
    let px_r = mat3_mul(skew(p_ab), r_ab);
    let mut x = [[0.0; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            x[i][j] = r_ab[i][j];
            x[i + 3][j] = px_r[i][j];
            x[i + 3][j + 3] = r_ab[i][j];
        }
    }
    x
}

/// Spatial motion cross-product matrix $\mathbf{v} \times = \mathrm{crm}(\mathbf{v})$
/// (Featherstone 2008, Eq. 2.31).
pub fn crm(v: [f64; 6]) -> [[f64; 6]; 6] {
    let wx = skew([v[0], v[1], v[2]]);
    let vx = skew([v[3], v[4], v[5]]);
    let mut m = [[0.0; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = wx[i][j];
            m[i + 3][j] = vx[i][j];
            m[i + 3][j + 3] = wx[i][j];
        }
    }
    m
}

/// Spatial force cross-product matrix $\mathbf{v} \times^* = \mathrm{crf}(\mathbf{v}) = -\mathrm{crm}(\mathbf{v})^T$
/// (Featherstone 2008, Eq. 2.32).
pub fn crf(v: [f64; 6]) -> [[f64; 6]; 6] {
    let wx = skew([v[0], v[1], v[2]]);
    let vx = skew([v[3], v[4], v[5]]);
    let mut m = [[0.0; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = wx[i][j];
            m[i][j + 3] = vx[i][j];
            m[i + 3][j + 3] = wx[i][j];
        }
    }
    m
}

/// Dual commutator matrix $C(\mathbf{h})$ satisfying $\mathbf{u} \times^* \mathbf{h} = C(\mathbf{h})\mathbf{u}$.
fn crf_bar(h: [f64; 6]) -> [[f64; 6]; 6] {
    let hwx = skew([h[0], h[1], h[2]]);
    let hvx = skew([h[3], h[4], h[5]]);
    let mut m = [[0.0; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = -hwx[i][j];
            m[i][j + 3] = -hvx[i][j];
            m[i + 3][j] = -hvx[i][j];
        }
    }
    m
}

/// Constructs the 6×6 rigid-body spatial inertia matrix about a link origin
/// (Featherstone 2008, Eq. 2.63).
pub fn spatial_inertia(mass: f64, com: [f64; 3], i_com: [[f64; 3]; 3]) -> [[f64; 6]; 6] {
    let cx = skew(com);
    let cx_cxt = mat3_mul(cx, mat3_t(cx));
    let mut out = [[0.0; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = i_com[i][j] + mass * cx_cxt[i][j];
            out[i][j + 3] = mass * cx[i][j];
            out[i + 3][j] = mass * cx[j][i];
            out[i + 3][j + 3] = if i == j { mass } else { 0.0 };
        }
    }
    out
}

/// Computes spatial motion cross product $\mathbf{v} \times \mathbf{w} = \mathrm{crm}(\mathbf{v})\mathbf{w}$
/// directly via 3D cross products without allocating a 6×6 matrix.
#[inline]
pub(crate) fn crm_vec(v: [f64; 6], w: [f64; 6]) -> [f64; 6] {
    let vw = [v[0], v[1], v[2]];
    let vv = [v[3], v[4], v[5]];
    let ww = [w[0], w[1], w[2]];
    let wv = [w[3], w[4], w[5]];
    let top = cross3(vw, ww);
    let bot = add3(cross3(vv, ww), cross3(vw, wv));
    [top[0], top[1], top[2], bot[0], bot[1], bot[2]]
}

/// Computes spatial force cross product $\mathbf{v} \times^* \mathbf{f} = \mathrm{crf}(\mathbf{v})\mathbf{f}$
/// directly via 3D cross products without allocating a 6×6 matrix.
#[inline]
pub(crate) fn crf_vec(v: [f64; 6], f: [f64; 6]) -> [f64; 6] {
    let vw = [v[0], v[1], v[2]];
    let vv = [v[3], v[4], v[5]];
    let fn_ = [f[0], f[1], f[2]];
    let ff = [f[3], f[4], f[5]];
    let top = add3(cross3(vw, fn_), cross3(vv, ff));
    let bot = cross3(vw, ff);
    [top[0], top[1], top[2], bot[0], bot[1], bot[2]]
}

/// Applies block-triangular Plücker motion transform $X = \begin{bmatrix} E & 0 \\ B & E \end{bmatrix}$
/// to a 6D motion vector in 27 multiplies instead of 36.
#[inline]
pub(crate) fn xform_motion_vec(x: &[[f64; 6]; 6], v: [f64; 6]) -> [f64; 6] {
    let mut out = [0.0; 6];
    for r in 0..3 {
        out[r] = x[r][0] * v[0] + x[r][1] * v[1] + x[r][2] * v[2];
        out[r + 3] = x[r + 3][0] * v[0]
            + x[r + 3][1] * v[1]
            + x[r + 3][2] * v[2]
            + x[r][0] * v[3]
            + x[r][1] * v[4]
            + x[r][2] * v[5];
    }
    out
}

/// Applies transpose of block-triangular Plücker motion transform
/// $X^T = \begin{bmatrix} E^T & B^T \\ 0 & E^T \end{bmatrix}$ to a 6D force vector in 27 multiplies.
#[inline]
pub(crate) fn xform_force_vec(x: &[[f64; 6]; 6], f: [f64; 6]) -> [f64; 6] {
    let mut out = [0.0; 6];
    for c in 0..3 {
        out[c] = x[0][c] * f[0]
            + x[1][c] * f[1]
            + x[2][c] * f[2]
            + x[3][c] * f[3]
            + x[4][c] * f[4]
            + x[5][c] * f[5];
        out[c + 3] = x[0][c] * f[3] + x[1][c] * f[4] + x[2][c] * f[5];
    }
    out
}

/// Maps a world-frame spatial wrench `[moment_about_origin; force]` to link frame `(r_world, p_world)`
/// via $({}^0 X_i)^T \mathbf{f}_w$.
#[inline]
fn xform_world_wrench_to_local(r_world: [[f64; 3]; 3], p_world: [f64; 3], f_w: [f64; 6]) -> [f64; 6] {
    let fw_n = [f_w[0], f_w[1], f_w[2]];
    let fw_f = [f_w[3], f_w[4], f_w[5]];
    let n_about_p = sub3(fw_n, cross3(p_world, fw_f));
    let mut out = [0.0; 6];
    for j in 0..3 {
        out[j] = r_world[0][j] * n_about_p[0] + r_world[1][j] * n_about_p[1] + r_world[2][j] * n_about_p[2];
        out[j + 3] = r_world[0][j] * fw_f[0] + r_world[1][j] * fw_f[1] + r_world[2][j] * fw_f[2];
    }
    out
}

/// Computes $Z = X^T I X$ for a symmetric 6×6 inertia $I$ and block-triangular Plücker motion
/// transform $X = \begin{bmatrix} E & 0 \\ B & E \end{bmatrix}$ exploiting both block sparsity and
/// symmetry (Featherstone 2008, Eq. 2.66).
#[inline]
pub(crate) fn transform_spatial_inertia(x: &[[f64; 6]; 6], i_mat: &[[f64; 6]; 6]) -> [[f64; 6]; 6] {
    let mut y00 = [[0.0; 3]; 3];
    let mut y10 = [[0.0; 3]; 3];
    let mut y11 = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let mut s00 = 0.0;
            let mut s10 = 0.0;
            let mut s11 = 0.0;
            for k in 0..3 {
                let ekc = x[k][c];
                let bkc = x[k + 3][c];
                s00 += i_mat[r][k] * ekc + i_mat[r][k + 3] * bkc;
                s10 += i_mat[r + 3][k] * ekc + i_mat[r + 3][k + 3] * bkc;
                s11 += i_mat[r + 3][k + 3] * ekc;
            }
            y00[r][c] = s00;
            y10[r][c] = s10;
            y11[r][c] = s11;
        }
    }

    let mut z = [[0.0; 6]; 6];
    for r in 0..3 {
        for c in 0..=r {
            let mut s00 = 0.0;
            let mut s11 = 0.0;
            for k in 0..3 {
                let ekr = x[k][r];
                let bkr = x[k + 3][r];
                s00 += ekr * y00[k][c] + bkr * y10[k][c];
                s11 += ekr * y11[k][c];
            }
            z[r][c] = s00;
            z[c][r] = s00;
            z[r + 3][c + 3] = s11;
            z[c + 3][r + 3] = s11;
        }
        for c in 0..3 {
            let s10 = x[0][r] * y10[0][c] + x[1][r] * y10[1][c] + x[2][r] * y10[2][c];
            z[r + 3][c] = s10;
            z[c][r + 3] = s10;
        }
    }
    z
}

// ------------------------------------------------------------------------------------------------
// Stack-allocated SPD linear algebra for n <= MAX_DOF
// ------------------------------------------------------------------------------------------------

/// Computes lower-triangular Cholesky factor $L$ ($A = L L^T$) for an SPD matrix ($dim \le N$).
pub(crate) fn cholesky_spd<const N: usize>(
    a: &[[f64; N]; N],
    dim: usize,
) -> Result<[[f64; N]; N], String> {
    let mut l = [[0.0; N]; N];
    for i in 0..dim {
        for j in 0..=i {
            let mut sum = a[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 {
                    return Err("SPD Cholesky factorization failed (singular or indefinite matrix)".into());
                }
                l[i][j] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    Ok(l)
}

/// Solves $(L L^T) x = b$ given lower-triangular Cholesky factor $L$ ($dim \le N$).
pub(crate) fn cholesky_solve<const N: usize>(
    l: &[[f64; N]; N],
    b: &[f64; N],
    dim: usize,
) -> [f64; N] {
    let mut y = [0.0; N];
    for i in 0..dim {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i][k] * y[k];
        }
        y[i] = s / l[i][i];
    }
    let mut x = [0.0; N];
    for i in (0..dim).rev() {
        let mut s = y[i];
        for k in (i + 1)..dim {
            s -= l[k][i] * x[k];
        }
        x[i] = s / l[i][i];
    }
    x
}

/// Computes $(L L^T)^{-1}$ given lower-triangular Cholesky factor $L$ ($dim \le N$).
pub(crate) fn invert_spd_from_chol<const N: usize>(
    l: &[[f64; N]; N],
    dim: usize,
) -> [[f64; N]; N] {
    let mut inv = [[0.0; N]; N];
    for col in 0..dim {
        let mut y = [0.0; N];
        for i in col..dim {
            let mut s = if i == col { 1.0 } else { 0.0 };
            for k in col..i {
                s -= l[i][k] * y[k];
            }
            y[i] = s / l[i][i];
        }
        for i in (0..dim).rev() {
            let mut s = y[i];
            for k in (i + 1)..dim {
                s -= l[k][i] * inv[k][col];
            }
            inv[i][col] = s / l[i][i];
        }
    }
    inv
}

/// Solves symmetric positive-definite $A x = b$ ($n \le \text{MAX\_DOF}$) via Cholesky $L L^T$.
pub(crate) fn solve_spd<const N: usize>(
    a: &[[f64; N]; N],
    b: &[f64; N],
    dim: usize,
) -> Result<[f64; N], String> {
    let l = cholesky_spd(a, dim)?;
    Ok(cholesky_solve(&l, b, dim))
}

// ------------------------------------------------------------------------------------------------
// SerialChain construction, parsing, presets, and validation
// ------------------------------------------------------------------------------------------------

impl SerialChain {
    /// Builds and validates a serial chain from explicit joint specs.
    pub fn new(
        joints: Vec<JointSpec>,
        tcp_rot: [[f64; 3]; 3],
        tcp_pos: [f64; 3],
        gravity: [f64; 3],
        q_nom: Vec<f64>,
    ) -> Result<Self, String> {
        if joints.is_empty() || joints.len() > MAX_DOF {
            return Err(format!(
                "serial chain DOF ({}) must be in 1..={MAX_DOF}",
                joints.len()
            ));
        }
        let mut normalized_joints = Vec::with_capacity(joints.len());
        let mut spatial_inertias = Vec::with_capacity(joints.len());
        for (idx, mut j) in joints.into_iter().enumerate() {
            if !j.axis.iter().all(|v| v.is_finite()) {
                return Err(format!("joint {} axis contains non-finite value", idx + 1));
            }
            let ax_n = norm3(j.axis);
            if ax_n < 1e-12 {
                return Err(format!("joint {} axis has zero length", idx + 1));
            }
            j.axis = scale3(j.axis, 1.0 / ax_n);
            if !j.mass.is_finite() || j.mass <= 0.0 {
                return Err(format!("joint {} link mass ({}) must be > 0 kg", idx + 1, j.mass));
            }
            if !j.com.iter().all(|v| v.is_finite()) || !j.parent_to_joint_pos.iter().all(|v| v.is_finite()) {
                return Err(format!("joint {} position / CoM contains non-finite value", idx + 1));
            }
            for r in 0..3 {
                for c in 0..3 {
                    if !j.parent_to_joint_rot[r][c].is_finite() || !j.inertia_com[r][c].is_finite() {
                        return Err(format!("joint {} rotation / inertia contains non-finite value", idx + 1));
                    }
                }
            }
            if j.q_max < j.q_min || !j.q_min.is_finite() || !j.q_max.is_finite() {
                return Err(format!("joint {} limits [{}, {}] invalid", idx + 1, j.q_min, j.q_max));
            }
            if !j.qd_max.is_finite() || j.qd_max <= 0.0 || !j.tau_max.is_finite() || j.tau_max <= 0.0 {
                return Err(format!("joint {} velocity/torque limit must be > 0", idx + 1));
            }
            // Validate 3x3 symmetry and positive-definiteness (Sylvester leading principal minors > 0)
            for r in 0..3 {
                for c in (r + 1)..3 {
                    if (j.inertia_com[r][c] - j.inertia_com[c][r]).abs() >= 1e-10 {
                        return Err(format!(
                            "joint {} CoM inertia tensor is not symmetric (I[{r},{c}] != I[{c},{r}])",
                            idx + 1
                        ));
                    }
                    let avg = 0.5 * (j.inertia_com[r][c] + j.inertia_com[c][r]);
                    j.inertia_com[r][c] = avg;
                    j.inertia_com[c][r] = avg;
                }
            }
            for d in 0..3 {
                if j.inertia_com[d][d] <= 0.0 {
                    return Err(format!("joint {} CoM inertia diagonal I[{d},{d}] must be > 0", idx + 1));
                }
            }
            let ic = &j.inertia_com;
            let minor2 = ic[0][0] * ic[1][1] - ic[0][1] * ic[0][1];
            let minor3 = ic[0][0] * (ic[1][1] * ic[2][2] - ic[1][2] * ic[1][2])
                - ic[0][1] * (ic[0][1] * ic[2][2] - ic[1][2] * ic[0][2])
                + ic[0][2] * (ic[0][1] * ic[1][2] - ic[1][1] * ic[0][2]);
            if minor2 <= 0.0 || minor3 <= 0.0 {
                return Err(format!(
                    "joint {} CoM inertia tensor is not positive-definite (Sylvester minors <= 0)",
                    idx + 1
                ));
            }
            spatial_inertias.push(spatial_inertia(j.mass, j.com, j.inertia_com));
            normalized_joints.push(j);
        }
        if !tcp_pos.iter().all(|v| v.is_finite()) || !gravity.iter().all(|v| v.is_finite()) {
            return Err("TCP position or gravity contains non-finite value".into());
        }
        let mut qn = q_nom;
        qn.resize(normalized_joints.len(), 0.0);
        for (i, qv) in qn.iter_mut().enumerate() {
            if !qv.is_finite() {
                return Err(format!("q_nom[{i}] is not finite"));
            }
            *qv = qv.clamp(normalized_joints[i].q_min, normalized_joints[i].q_max);
        }
        Ok(SerialChain {
            joints: normalized_joints,
            spatial_inertias,
            tcp_rot,
            tcp_pos,
            gravity,
            q_nom: qn,
        })
    }

    pub fn n_dof(&self) -> usize {
        self.joints.len()
    }

    /// Parses a compact JSON serial-chain specification.
    pub fn from_json_str(json_str: &str) -> Result<Self, String> {
        let trimmed = json_str.trim();
        if trimmed.is_empty() {
            return Err("chain_json is empty".into());
        }
        let parsed: ChainJson = serde_json::from_str(trimmed)
            .map_err(|e| format!("failed to parse chain_json: {e}"))?;
        let mut joints = Vec::with_capacity(parsed.joints.len());
        for (i, j) in parsed.joints.into_iter().enumerate() {
            let jtype = match j.kind.as_deref() {
                Some(s) => JointType::parse(s)?,
                None => JointType::Revolute,
            };
            let axis = j.axis.unwrap_or([0.0, 0.0, 1.0]);
            let rot = match (j.rot, j.rpy) {
                (Some(r), _) => r,
                (None, Some(rpy)) => euler_xyz_to_rot(rpy),
                (None, None) => I3,
            };
            let pos = j.pos.unwrap_or([0.0, 0.0, 0.0]);
            let mass = j.mass.unwrap_or(1.0);
            let com = j.com.unwrap_or([0.0, 0.0, 0.0]);
            let inertia_com = match j.inertia {
                Some(InertiaJson::Diag(d)) => [[d[0], 0.0, 0.0], [0.0, d[1], 0.0], [0.0, 0.0, d[2]]],
                Some(InertiaJson::Mat(m)) => m,
                None => {
                    let i_def = (0.05 * mass).max(1e-3);
                    [[i_def, 0.0, 0.0], [0.0, i_def, 0.0], [0.0, 0.0, i_def]]
                }
            };
            let default_lim = match jtype {
                JointType::Revolute => [-PI, PI],
                JointType::Prismatic => [-2.0, 2.0],
            };
            let (q_min, q_max) = match (j.limits, j.q_min, j.q_max) {
                (Some([lo, hi]), _, _) => (lo, hi),
                (None, lo, hi) => (lo.unwrap_or(default_lim[0]), hi.unwrap_or(default_lim[1])),
            };
            joints.push(JointSpec {
                name: j.name.unwrap_or_else(|| format!("j{}", i + 1)),
                joint_type: jtype,
                axis,
                parent_to_joint_rot: rot,
                parent_to_joint_pos: pos,
                mass,
                com,
                inertia_com,
                q_min,
                q_max,
                qd_max: j.qd_max.unwrap_or(1e6),
                tau_max: j.tau_max.unwrap_or(1e6),
            });
        }
        let tcp_rot = match (parsed.tcp_rot, parsed.tcp_rpy) {
            (Some(r), _) => r,
            (None, Some(rpy)) => euler_xyz_to_rot(rpy),
            (None, None) => I3,
        };
        let tcp_pos = parsed.tcp_pos.unwrap_or([0.0, 0.0, 0.0]);
        let gravity = parsed.gravity.unwrap_or([0.0, 0.0, -9.81]);
        let q_nom = parsed.q_nom.unwrap_or_default();
        SerialChain::new(joints, tcp_rot, tcp_pos, gravity, q_nom)
    }

    /// Resolves either a built-in preset (`"Planar 2R"`, `"3R Spatial"`, `"6R Articulated"`) or
    /// `"Custom JSON"` from `chain_json`, optionally verifying/adapting to `expected_dof`.
    pub fn from_preset_or_json(
        preset: &str,
        chain_json: &str,
        expected_dof: usize,
    ) -> Result<Self, String> {
        if !(1..=MAX_DOF).contains(&expected_dof) {
            return Err(format!("n_dof ({expected_dof}) must be in 1..={MAX_DOF}"));
        }
        if preset == "Custom JSON" || preset.trim().is_empty() {
            let chain = SerialChain::from_json_str(chain_json)?;
            if chain.n_dof() != expected_dof {
                return Err(format!(
                    "chain_json defines {} joint(s), but n_dof is {expected_dof}",
                    chain.n_dof()
                ));
            }
            return Ok(chain);
        }
        Self::preset(preset, expected_dof)
    }

    /// Constructs one of the built-in benchmark serial chains.
    pub fn preset(name: &str, n_dof: usize) -> Result<Self, String> {
        if !(1..=MAX_DOF).contains(&n_dof) {
            return Err(format!("n_dof ({n_dof}) must be in 1..={MAX_DOF}"));
        }
        let make_link = |idx: usize, axis: [f64; 3], pos: [f64; 3], com: [f64; 3], mass: f64, i_diag: [f64; 3]| {
            JointSpec {
                name: format!("j{}", idx + 1),
                joint_type: JointType::Revolute,
                axis,
                parent_to_joint_rot: I3,
                parent_to_joint_pos: pos,
                mass,
                com,
                inertia_com: [
                    [i_diag[0], 0.0, 0.0],
                    [0.0, i_diag[1], 0.0],
                    [0.0, 0.0, i_diag[2]],
                ],
                q_min: -PI,
                q_max: PI,
                qd_max: 10.0,
                tau_max: 200.0,
            }
        };
        match name {
            "Planar 2R" => {
                let mut joints = vec![
                    make_link(0, [0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.25, 0.0, 0.0], 2.0, [0.01, 0.05, 0.05]),
                    make_link(1, [0.0, 0.0, 1.0], [0.5, 0.0, 0.0], [0.20, 0.0, 0.0], 1.5, [0.01, 0.03, 0.03]),
                ];
                for i in 2..n_dof {
                    joints.push(make_link(i, [0.0, 0.0, 1.0], [0.3, 0.0, 0.0], [0.15, 0.0, 0.0], 1.0, [0.005, 0.01, 0.01]));
                }
                joints.truncate(n_dof);
                SerialChain::new(joints, I3, [0.4, 0.0, 0.0], [0.0, 0.0, -9.81], vec![0.0; n_dof])
            }
            "3R Spatial" => {
                let mut joints = vec![
                    make_link(0, [0.0, 0.0, 1.0], [0.0, 0.0, 0.25], [0.0, 0.0, 0.1], 3.0, [0.04, 0.04, 0.02]),
                    make_link(1, [0.0, 1.0, 0.0], [0.0, 0.0, 0.15], [0.25, 0.0, 0.0], 2.5, [0.02, 0.06, 0.06]),
                    make_link(2, [0.0, 1.0, 0.0], [0.5, 0.0, 0.0], [0.20, 0.0, 0.0], 1.8, [0.015, 0.04, 0.04]),
                ];
                for i in 3..n_dof {
                    joints.push(make_link(i, [0.0, 1.0, 0.0], [0.3, 0.0, 0.0], [0.15, 0.0, 0.0], 1.0, [0.005, 0.01, 0.01]));
                }
                joints.truncate(n_dof);
                SerialChain::new(joints, I3, [0.4, 0.0, 0.0], [0.0, 0.0, -9.81], vec![0.0; n_dof])
            }
            "6R Articulated" => {
                let mut joints = vec![
                    make_link(0, [0.0, 0.0, 1.0], [0.0, 0.0, 0.30], [0.0, 0.0, 0.08], 3.5, [0.05, 0.05, 0.03]),
                    make_link(1, [0.0, 1.0, 0.0], [0.0, 0.0, 0.12], [0.0, 0.0, 0.22], 3.0, [0.07, 0.07, 0.02]),
                    make_link(2, [0.0, 1.0, 0.0], [0.0, 0.0, 0.45], [0.20, 0.0, 0.0], 2.2, [0.015, 0.05, 0.05]),
                    make_link(3, [1.0, 0.0, 0.0], [0.40, 0.0, 0.05], [0.08, 0.0, 0.0], 1.2, [0.01, 0.012, 0.012]),
                    make_link(4, [0.0, 1.0, 0.0], [0.12, 0.0, 0.0], [0.04, 0.0, 0.0], 0.8, [0.006, 0.006, 0.006]),
                    make_link(5, [1.0, 0.0, 0.0], [0.08, 0.0, 0.0], [0.03, 0.0, 0.0], 0.5, [0.003, 0.003, 0.003]),
                ];
                for i in 6..n_dof {
                    joints.push(make_link(i, [0.0, 0.0, 1.0], [0.08, 0.0, 0.0], [0.03, 0.0, 0.0], 0.4, [0.002, 0.002, 0.002]));
                }
                joints.truncate(n_dof);
                SerialChain::new(joints, I3, [0.10, 0.0, 0.0], [0.0, 0.0, -9.81], vec![0.0; n_dof])
            }
            other => Err(format!("unknown robotics chain preset '{other}'")),
        }
    }

    fn check_q_len(&self, q: &[f64], label: &str) -> Result<(), String> {
        if q.len() != self.joints.len() {
            return Err(format!("{label} length ({}) does not match chain DOF ({})", q.len(), self.joints.len()));
        }
        if !q.iter().all(|v| v.is_finite()) {
            return Err(format!("{label} contains non-finite value"));
        }
        Ok(())
    }

    #[inline]
    fn joint_transform(&self, i: usize, q_i: f64) -> ([f64; 6], [[f64; 3]; 3], [f64; 3], [[f64; 6]; 6]) {
        let j = &self.joints[i];
        let a = j.axis;
        let (s_axis, r_j, p_j) = match j.joint_type {
            JointType::Revolute => ([a[0], a[1], a[2], 0.0, 0.0, 0.0], rodrigues(a, q_i), [0.0; 3]),
            JointType::Prismatic => ([0.0, 0.0, 0.0, a[0], a[1], a[2]], I3, scale3(a, q_i)),
        };
        let r_p_i = mat3_mul(j.parent_to_joint_rot, r_j);
        let p_p_i = add3(j.parent_to_joint_pos, mat3_vec(j.parent_to_joint_rot, p_j));
        let x_i_p = spatial_xform_motion(r_p_i, p_p_i);
        (s_axis, r_p_i, p_p_i, x_i_p)
    }

    /// Evaluates forward kinematics for every link frame and the end-effector TCP.
    pub fn fk(&self, q: &[f64]) -> Result<FkState, String> {
        self.check_q_len(q, "q")?;
        let n = self.joints.len();
        let mut r_world = [I3; MAX_DOF];
        let mut p_world = [[0.0; 3]; MAX_DOF];
        let mut x_i_p = [[[0.0; 6]; 6]; MAX_DOF];
        let mut s_axis = [[0.0; 6]; MAX_DOF];

        let mut r_cur = I3;
        let mut p_cur = [0.0; 3];
        for i in 0..n {
            let (s, r_p_i, p_p_i, x) = self.joint_transform(i, q[i]);
            p_cur = add3(p_cur, mat3_vec(r_cur, p_p_i));
            r_cur = mat3_mul(r_cur, r_p_i);
            r_world[i] = r_cur;
            p_world[i] = p_cur;
            x_i_p[i] = x;
            s_axis[i] = s;
        }
        let tcp_rot = mat3_mul(r_cur, self.tcp_rot);
        let tcp_pos = add3(p_cur, mat3_vec(r_cur, self.tcp_pos));
        Ok(FkState {
            n_dof: n,
            r_world,
            p_world,
            x_i_p,
            s_axis,
            tcp_rot,
            tcp_pos,
        })
    }

    /// World-frame geometric Jacobian at the TCP origin in `[linear(3); angular(3)]` row order.
    pub fn task_jacobian(&self, q: &[f64]) -> Result<TaskJacobian, String> {
        let fk = self.fk(q)?;
        Ok(self.task_jacobian_from_fk(&fk))
    }

    pub(crate) fn task_jacobian_from_fk(&self, fk: &FkState) -> TaskJacobian {
        let mut cols = [[0.0; 6]; MAX_DOF];
        for i in 0..fk.n_dof {
            let z = mat3_vec(fk.r_world[i], self.joints[i].axis);
            match self.joints[i].joint_type {
                JointType::Revolute => {
                    let jv = cross3(z, sub3(fk.tcp_pos, fk.p_world[i]));
                    cols[i] = [jv[0], jv[1], jv[2], z[0], z[1], z[2]];
                }
                JointType::Prismatic => {
                    cols[i] = [z[0], z[1], z[2], 0.0, 0.0, 0.0];
                }
            }
        }
        TaskJacobian { n_dof: fk.n_dof, cols }
    }

    /// Featherstone spatial Jacobian at the TCP origin in `[angular(3); linear(3)]` order.
    pub fn spatial_jacobian(&self, q: &[f64]) -> Result<TaskJacobian, String> {
        let tj = self.task_jacobian(q)?;
        let mut cols = [[0.0; 6]; MAX_DOF];
        for i in 0..tj.n_dof {
            let c = tj.cols[i];
            cols[i] = [c[3], c[4], c[5], c[0], c[1], c[2]];
        }
        Ok(TaskJacobian { n_dof: tj.n_dof, cols })
    }

    /// Computes classical task-space drift acceleration $\dot{J}(q,\dot{q})\dot{q} = [\mathbf{a}_{\mathrm{lin}}; \boldsymbol{\alpha}_{\mathrm{ang}}]$
    /// in world coordinates at $\ddot{q} = 0$, $\mathbf{g} = 0$.
    pub fn classical_tcp_drift_accel(&self, q: &[f64], qd: &[f64]) -> Result<[f64; 6], String> {
        self.check_q_len(q, "q")?;
        self.check_q_len(qd, "qd")?;
        let fk = self.fk(q)?;
        Ok(self.classical_tcp_drift_accel_from_fk(&fk, qd))
    }

    pub(crate) fn classical_tcp_drift_accel_from_fk(&self, fk: &FkState, qd: &[f64]) -> [f64; 6] {
        let n = fk.n_dof;
        let mut v = [[0.0; 6]; MAX_DOF];
        let mut a = [[0.0; 6]; MAX_DOF];
        for i in 0..n {
            let x = &fk.x_i_p[i];
            let s = fk.s_axis[i];
            let vp = if i > 0 { v[i - 1] } else { [0.0; 6] };
            let ap = if i > 0 { a[i - 1] } else { [0.0; 6] };
            let sqd = scale6(s, qd[i]);
            v[i] = add6(xform_motion_vec(x, vp), sqd);
            let c_v = crm_vec(v[i], sqd);
            a[i] = add6(xform_motion_vec(x, ap), c_v);
        }
        let rn = fk.r_world[n - 1];
        let r_tcp_w = mat3_vec(rn, self.tcp_pos);
        let w_w = mat3_vec(rn, [v[n - 1][0], v[n - 1][1], v[n - 1][2]]);
        let v_w = add3(mat3_vec(rn, [v[n - 1][3], v[n - 1][4], v[n - 1][5]]), cross3(w_w, r_tcp_w));
        let alpha_w = mat3_vec(rn, [a[n - 1][0], a[n - 1][1], a[n - 1][2]]);
        let a_sp_w = add3(mat3_vec(rn, [a[n - 1][3], a[n - 1][4], a[n - 1][5]]), cross3(alpha_w, r_tcp_w));
        let a_cl_w = add3(a_sp_w, cross3(w_w, v_w));
        [a_cl_w[0], a_cl_w[1], a_cl_w[2], alpha_w[0], alpha_w[1], alpha_w[2]]
    }

    /// Computes both zero-accel RNEA bias torque $C(q,\dot{q})\dot{q} + \mathbf{g}(q)$ and
    /// classical TCP drift acceleration $\dot{J}(q,\dot{q})\dot{q}$ in a single kinematics/velocity pass.
    pub(crate) fn rnea_bias_and_tcp_drift_from_fk(
        &self,
        fk: &FkState,
        qd: &[f64],
    ) -> ([f64; MAX_DOF], [f64; 6]) {
        let n = fk.n_dof;
        let mut v = [[0.0; 6]; MAX_DOF];
        let mut a_drift = [[0.0; 6]; MAX_DOF];
        let mut f = [[0.0; 6]; MAX_DOF];
        let neg_g = [-self.gravity[0], -self.gravity[1], -self.gravity[2]];

        for i in 0..n {
            let x = &fk.x_i_p[i];
            let s = fk.s_axis[i];
            let vp = if i > 0 { v[i - 1] } else { [0.0; 6] };
            let ap = if i > 0 { a_drift[i - 1] } else { [0.0; 6] };
            let sqd = scale6(s, qd[i]);
            v[i] = add6(xform_motion_vec(x, vp), sqd);
            let c_v = crm_vec(v[i], sqd);
            let a_d = add6(xform_motion_vec(x, ap), c_v);
            a_drift[i] = a_d;
            // Gravity enters link i's pure linear acceleration as R_0_i^T (-g) since a0 has zero angular part.
            let r = &fk.r_world[i];
            let g_loc = [
                r[0][0] * neg_g[0] + r[1][0] * neg_g[1] + r[2][0] * neg_g[2],
                r[0][1] * neg_g[0] + r[1][1] * neg_g[1] + r[2][1] * neg_g[2],
                r[0][2] * neg_g[0] + r[1][2] * neg_g[1] + r[2][2] * neg_g[2],
            ];
            let a_rnea = [a_d[0], a_d[1], a_d[2], a_d[3] + g_loc[0], a_d[4] + g_loc[1], a_d[5] + g_loc[2]];
            let inertia = &self.spatial_inertias[i];
            let iv = mat6_vec(inertia, v[i]);
            f[i] = add6(mat6_vec(inertia, a_rnea), crf_vec(v[i], iv));
        }

        let mut tau = [0.0; MAX_DOF];
        for i in (0..n).rev() {
            tau[i] = dot6(fk.s_axis[i], f[i]);
            if i > 0 {
                f[i - 1] = add6(f[i - 1], xform_force_vec(&fk.x_i_p[i], f[i]));
            }
        }

        let rn = fk.r_world[n - 1];
        let r_tcp_w = mat3_vec(rn, self.tcp_pos);
        let w_w = mat3_vec(rn, [v[n - 1][0], v[n - 1][1], v[n - 1][2]]);
        let v_w = add3(mat3_vec(rn, [v[n - 1][3], v[n - 1][4], v[n - 1][5]]), cross3(w_w, r_tcp_w));
        let alpha_w = mat3_vec(rn, [a_drift[n - 1][0], a_drift[n - 1][1], a_drift[n - 1][2]]);
        let a_sp_w = add3(mat3_vec(rn, [a_drift[n - 1][3], a_drift[n - 1][4], a_drift[n - 1][5]]), cross3(alpha_w, r_tcp_w));
        let a_cl_w = add3(a_sp_w, cross3(w_w, v_w));
        (tau, [a_cl_w[0], a_cl_w[1], a_cl_w[2], alpha_w[0], alpha_w[1], alpha_w[2]])
    }

    /// Converts a world force/torque pair `(force, torque)` applied at world point `point` into a
    /// spatial wrench `[moment_about_world_origin; force]` suitable for `rnea_with_ext` / `aba_with_ext`.
    pub fn wrench_at_world_point(point: [f64; 3], force: [f64; 3], torque: [f64; 3]) -> [f64; 6] {
        let n0 = add3(torque, cross3(point, force));
        [n0[0], n0[1], n0[2], force[0], force[1], force[2]]
    }

    /// Stack-allocated RNEA inverse dynamics reusing a precomputed [`FkState`].
    pub(crate) fn rnea_from_fk(
        &self,
        fk: &FkState,
        qd: &[f64],
        qdd: &[f64],
        f_ext_world: &[[f64; 6]],
    ) -> [f64; MAX_DOF] {
        let n = fk.n_dof;
        let mut v = [[0.0; 6]; MAX_DOF];
        let mut a = [[0.0; 6]; MAX_DOF];
        let mut f = [[0.0; 6]; MAX_DOF];
        let a0 = [0.0, 0.0, 0.0, -self.gravity[0], -self.gravity[1], -self.gravity[2]];

        for i in 0..n {
            let x = &fk.x_i_p[i];
            let s = fk.s_axis[i];
            let vp = if i > 0 { v[i - 1] } else { [0.0; 6] };
            let ap = if i > 0 { a[i - 1] } else { a0 };
            let sqd = scale6(s, qd[i]);
            v[i] = add6(xform_motion_vec(x, vp), sqd);
            let c_v = crm_vec(v[i], sqd);
            a[i] = add6(add6(xform_motion_vec(x, ap), scale6(s, qdd[i])), c_v);
            let inertia = &self.spatial_inertias[i];
            let iv = mat6_vec(inertia, v[i]);
            f[i] = add6(mat6_vec(inertia, a[i]), crf_vec(v[i], iv));
            if let Some(f_w) = f_ext_world.get(i) {
                f[i] = sub6(f[i], xform_world_wrench_to_local(fk.r_world[i], fk.p_world[i], *f_w));
            }
        }

        let mut tau = [0.0; MAX_DOF];
        for i in (0..n).rev() {
            tau[i] = dot6(fk.s_axis[i], f[i]);
            if i > 0 {
                f[i - 1] = add6(f[i - 1], xform_force_vec(&fk.x_i_p[i], f[i]));
            }
        }
        tau
    }

    /// Recursive Newton–Euler Algorithm (Featherstone 2008, Table 5.1):
    /// $\boldsymbol{\tau} = M(q)\ddot{q} + C(q,\dot{q})\dot{q} + \mathbf{g}(q)$.
    pub fn rnea(&self, q: &[f64], qd: &[f64], qdd: &[f64]) -> Result<Vec<f64>, String> {
        self.rnea_with_ext(q, qd, qdd, &[])
    }

    /// RNEA with optional per-link external spatial wrenches `f_ext_world[i]` acting ON link `i`
    /// in world coordinates about the world origin.
    pub fn rnea_with_ext(
        &self,
        q: &[f64],
        qd: &[f64],
        qdd: &[f64],
        f_ext_world: &[[f64; 6]],
    ) -> Result<Vec<f64>, String> {
        self.check_q_len(q, "q")?;
        self.check_q_len(qd, "qd")?;
        self.check_q_len(qdd, "qdd")?;
        let fk = self.fk(q)?;
        let n = fk.n_dof;
        if !f_ext_world.is_empty() && f_ext_world.len() != n {
            return Err(format!("f_ext_world length ({}) must be 0 or {n}", f_ext_world.len()));
        }
        let tau = self.rnea_from_fk(&fk, qd, qdd, f_ext_world);
        Ok(tau[..n].to_vec())
    }

    /// Composite Rigid Body Algorithm (Featherstone 2008, Table 6.2) stack-allocated variant.
    pub(crate) fn crba_from_fk(&self, fk: &FkState) -> [[f64; MAX_DOF]; MAX_DOF] {
        let n = fk.n_dof;
        let mut ic = [[[0.0; 6]; 6]; MAX_DOF];
        for i in 0..n {
            ic[i] = self.spatial_inertias[i];
        }
        for i in (1..n).rev() {
            let tmp = transform_spatial_inertia(&fk.x_i_p[i], &ic[i]);
            for r in 0..6 {
                for c in 0..6 {
                    ic[i - 1][r][c] += tmp[r][c];
                }
            }
        }
        let mut m = [[0.0; MAX_DOF]; MAX_DOF];
        for i in 0..n {
            let mut f_vec = mat6_vec(&ic[i], fk.s_axis[i]);
            m[i][i] = dot6(fk.s_axis[i], f_vec);
            let mut j = i;
            while j > 0 {
                f_vec = xform_force_vec(&fk.x_i_p[j], f_vec);
                j -= 1;
                let val = dot6(f_vec, fk.s_axis[j]);
                m[i][j] = val;
                m[j][i] = val;
            }
        }
        m
    }

    /// Joint-space symmetric positive-definite inertia matrix $M(q) \in \mathbb{R}^{n\times n}$ via CRBA.
    pub fn crba(&self, q: &[f64]) -> Result<Vec<Vec<f64>>, String> {
        let fk = self.fk(q)?;
        let m = self.crba_from_fk(&fk);
        let n = fk.n_dof;
        Ok((0..n).map(|i| m[i][..n].to_vec()).collect())
    }

    /// Stack-allocated ABA forward dynamics reusing a precomputed [`FkState`] (zero heap allocations).
    pub(crate) fn aba_from_fk_stack(
        &self,
        fk: &FkState,
        qd: &[f64],
        tau: &[f64],
        f_ext_world: &[[f64; 6]],
    ) -> Result<[f64; MAX_DOF], String> {
        let n = fk.n_dof;
        let mut v = [[0.0; 6]; MAX_DOF];
        let mut c = [[0.0; 6]; MAX_DOF];
        let mut ia = [[[0.0; 6]; 6]; MAX_DOF];
        let mut pa = [[0.0; 6]; MAX_DOF];

        for i in 0..n {
            let x = &fk.x_i_p[i];
            let s = fk.s_axis[i];
            let vp = if i > 0 { v[i - 1] } else { [0.0; 6] };
            let sqd = scale6(s, qd[i]);
            v[i] = add6(xform_motion_vec(x, vp), sqd);
            c[i] = crm_vec(v[i], sqd);
            ia[i] = self.spatial_inertias[i];
            pa[i] = crf_vec(v[i], mat6_vec(&ia[i], v[i]));
            if let Some(f_w) = f_ext_world.get(i) {
                pa[i] = sub6(pa[i], xform_world_wrench_to_local(fk.r_world[i], fk.p_world[i], *f_w));
            }
        }

        let mut u_vec = [[0.0; 6]; MAX_DOF];
        let mut d = [0.0; MAX_DOF];
        let mut u = [0.0; MAX_DOF];

        for i in (0..n).rev() {
            let s = fk.s_axis[i];
            u_vec[i] = mat6_vec(&ia[i], s);
            d[i] = dot6(s, u_vec[i]);
            if !d[i].is_finite() || d[i] <= 1e-15 {
                return Err(format!("ABA singular articulated inertia at joint {}", i + 1));
            }
            u[i] = tau[i] - dot6(s, pa[i]);
            if i > 0 {
                let inv_d = 1.0 / d[i];
                let mut i_a = ia[i];
                for r in 0..6 {
                    let ur = u_vec[i][r] * inv_d;
                    for col in 0..6 {
                        i_a[r][col] -= ur * u_vec[i][col];
                    }
                }
                let p_a = add6(add6(pa[i], mat6_vec(&i_a, c[i])), scale6(u_vec[i], u[i] * inv_d));
                let x = &fk.x_i_p[i];
                let i_parent = transform_spatial_inertia(x, &i_a);
                for r in 0..6 {
                    for col in 0..6 {
                        ia[i - 1][r][col] += i_parent[r][col];
                    }
                }
                pa[i - 1] = add6(pa[i - 1], xform_force_vec(x, p_a));
            }
        }

        let a0 = [0.0, 0.0, 0.0, -self.gravity[0], -self.gravity[1], -self.gravity[2]];
        let mut a = [[0.0; 6]; MAX_DOF];
        let mut qdd = [0.0; MAX_DOF];
        for i in 0..n {
            let ap = if i > 0 { a[i - 1] } else { a0 };
            let a_prime = add6(xform_motion_vec(&fk.x_i_p[i], ap), c[i]);
            qdd[i] = (u[i] - dot6(u_vec[i], a_prime)) / d[i];
            a[i] = add6(a_prime, scale6(fk.s_axis[i], qdd[i]));
        }
        Ok(qdd)
    }

    /// Stack-allocated ABA forward dynamics (zero heap allocations).
    pub(crate) fn aba_stack(&self, q: &[f64], qd: &[f64], tau: &[f64]) -> Result<[f64; MAX_DOF], String> {
        self.check_q_len(q, "q")?;
        self.check_q_len(qd, "qd")?;
        self.check_q_len(tau, "tau")?;
        let fk = self.fk(q)?;
        self.aba_from_fk_stack(&fk, qd, tau, &[])
    }

    /// Articulated Body Algorithm (Featherstone 2008, Table 7.1) forward dynamics
    /// $\ddot{q} = M(q)^{-1}(\tau - C(q,\dot{q})\dot{q} - \mathbf{g}(q))$.
    pub fn aba(&self, q: &[f64], qd: &[f64], tau: &[f64]) -> Result<Vec<f64>, String> {
        self.aba_with_ext(q, qd, tau, &[])
    }

    /// ABA forward dynamics with optional per-link world external wrenches `f_ext_world[i]`.
    pub fn aba_with_ext(
        &self,
        q: &[f64],
        qd: &[f64],
        tau: &[f64],
        f_ext_world: &[[f64; 6]],
    ) -> Result<Vec<f64>, String> {
        self.check_q_len(q, "q")?;
        self.check_q_len(qd, "qd")?;
        self.check_q_len(tau, "tau")?;
        let fk = self.fk(q)?;
        let n = fk.n_dof;
        if !f_ext_world.is_empty() && f_ext_world.len() != n {
            return Err(format!("f_ext_world length ({}) must be 0 or {n}", f_ext_world.len()));
        }
        let qdd = self.aba_from_fk_stack(&fk, qd, tau, f_ext_world)?;
        Ok(qdd[..n].to_vec())
    }

    /// Stack-allocated analytical RNEA derivatives reusing a precomputed [`FkState`] with contiguous
    /// `[i][k][r]` 6D vectors and zero heap allocations (Carpentier & Mansard 2018).
    pub(crate) fn rnea_derivatives_from_fk_stack(
        &self,
        fk: &FkState,
        qd: &[f64],
        qdd: &[f64],
    ) -> RneaDerivativesStack {
        let n = fk.n_dof;
        let a0 = [0.0, 0.0, 0.0, -self.gravity[0], -self.gravity[1], -self.gravity[2]];

        let mut v = [[0.0; 6]; MAX_DOF];
        let mut a = [[0.0; 6]; MAX_DOF];
        let mut f = [[0.0; 6]; MAX_DOF];

        let mut dv_dq = [[[0.0; 6]; MAX_DOF]; MAX_DOF];
        let mut da_dq = [[[0.0; 6]; MAX_DOF]; MAX_DOF];
        let mut dv_dqd = [[[0.0; 6]; MAX_DOF]; MAX_DOF];
        let mut da_dqd = [[[0.0; 6]; MAX_DOF]; MAX_DOF];
        let mut df_dq = [[[0.0; 6]; MAX_DOF]; MAX_DOF];
        let mut df_dqd = [[[0.0; 6]; MAX_DOF]; MAX_DOF];

        for i in 0..n {
            let x = &fk.x_i_p[i];
            let s = fk.s_axis[i];
            let vp = if i > 0 { v[i - 1] } else { [0.0; 6] };
            let ap = if i > 0 { a[i - 1] } else { a0 };
            let x_vp = xform_motion_vec(x, vp);
            let x_ap = xform_motion_vec(x, ap);
            let sqd = scale6(s, qd[i]);
            v[i] = add6(x_vp, sqd);
            a[i] = add6(add6(x_ap, scale6(s, qdd[i])), crm_vec(v[i], sqd));

            let inertia = &self.spatial_inertias[i];
            let iv = mat6_vec(inertia, v[i]);
            f[i] = add6(mat6_vec(inertia, a[i]), crf_vec(v[i], iv));

            if i > 0 {
                for k in 0..i {
                    dv_dq[i][k] = xform_motion_vec(x, dv_dq[i - 1][k]);
                    da_dq[i][k] = xform_motion_vec(x, da_dq[i - 1][k]);
                    dv_dqd[i][k] = xform_motion_vec(x, dv_dqd[i - 1][k]);
                    da_dqd[i][k] = xform_motion_vec(x, da_dqd[i - 1][k]);
                }
            }

            dv_dq[i][i] = crm_vec(x_vp, s);
            da_dq[i][i] = crm_vec(x_ap, s);

            for k in 0..=i {
                da_dq[i][k] = sub6(da_dq[i][k], crm_vec(sqd, dv_dq[i][k]));
            }

            dv_dqd[i][i] = s;
            da_dqd[i][i] = crm_vec(v[i], s);
            for k in 0..i {
                da_dqd[i][k] = sub6(da_dqd[i][k], crm_vec(sqd, dv_dqd[i][k]));
            }

            // B_i = crf(v_i)*I_i + crf_bar(I_i*v_i)
            let crf_v = crf(v[i]);
            let crf_i = mat6_mul(&crf_v, inertia);
            let cb = crf_bar(iv);
            let mut b_i = [[0.0; 6]; 6];
            for r in 0..6 {
                for c in 0..6 {
                    b_i[r][c] = crf_i[r][c] + cb[r][c];
                }
            }

            for k in 0..=i {
                df_dq[i][k] = add6(mat6_vec(inertia, da_dq[i][k]), mat6_vec(&b_i, dv_dq[i][k]));
                df_dqd[i][k] = add6(mat6_vec(inertia, da_dqd[i][k]), mat6_vec(&b_i, dv_dqd[i][k]));
            }
        }

        let mut dtau_dq = [[0.0; MAX_DOF]; MAX_DOF];
        let mut dtau_dqd = [[0.0; MAX_DOF]; MAX_DOF];
        let mut f_net = f[n - 1];
        let mut f_net_dq = df_dq[n - 1];
        let mut f_net_dqd = df_dqd[n - 1];

        for i in (0..n).rev() {
            let s = fk.s_axis[i];
            for k in 0..n {
                dtau_dq[i][k] = dot6(s, f_net_dq[k]);
                dtau_dqd[i][k] = dot6(s, f_net_dqd[k]);
            }
            if i > 0 {
                let x = &fk.x_i_p[i];
                let extra = xform_force_vec(x, crf_vec(s, f_net));
                f_net = add6(f[i - 1], xform_force_vec(x, f_net));
                for k in 0..n {
                    let mut fq = xform_force_vec(x, f_net_dq[k]);
                    let mut fqd = xform_force_vec(x, f_net_dqd[k]);
                    if k < i {
                        fq = add6(fq, df_dq[i - 1][k]);
                        fqd = add6(fqd, df_dqd[i - 1][k]);
                    }
                    f_net_dq[k] = fq;
                    f_net_dqd[k] = fqd;
                }
                f_net_dq[i] = add6(f_net_dq[i], extra);
            }
        }

        let dtau_dqdd = self.crba_from_fk(fk);
        RneaDerivativesStack { dtau_dq, dtau_dqd, dtau_dqdd }
    }

    /// Analytical derivatives of RNEA inverse dynamics (Carpentier & Mansard 2018):
    /// returns $\partial\tau/\partial q$, $\partial\tau/\partial\dot{q}$, and $\partial\tau/\partial\ddot{q} = M(q)$.
    pub fn rnea_derivatives(
        &self,
        q: &[f64],
        qd: &[f64],
        qdd: &[f64],
    ) -> Result<RneaDerivatives, String> {
        self.check_q_len(q, "q")?;
        self.check_q_len(qd, "qd")?;
        self.check_q_len(qdd, "qdd")?;
        let fk = self.fk(q)?;
        let n = fk.n_dof;
        let d = self.rnea_derivatives_from_fk_stack(&fk, qd, qdd);
        Ok(RneaDerivatives {
            dtau_dq: (0..n).map(|i| d.dtau_dq[i][..n].to_vec()).collect(),
            dtau_dqd: (0..n).map(|i| d.dtau_dqd[i][..n].to_vec()).collect(),
            dtau_dqdd: (0..n).map(|i| d.dtau_dqdd[i][..n].to_vec()).collect(),
        })
    }

    /// Stack-allocated analytical derivatives of ABA forward dynamics in a single `fk` pass
    /// with zero heap allocations.
    pub(crate) fn aba_derivatives_stack(
        &self,
        q: &[f64],
        qd: &[f64],
        tau: &[f64],
    ) -> Result<AbaDerivativesStack, String> {
        self.check_q_len(q, "q")?;
        self.check_q_len(qd, "qd")?;
        self.check_q_len(tau, "tau")?;
        let fk = self.fk(q)?;
        let n = fk.n_dof;
        let qdd = self.aba_from_fk_stack(&fk, qd, tau, &[])?;
        let rnea_d = self.rnea_derivatives_from_fk_stack(&fk, qd, &qdd[..n]);
        let l_chol = cholesky_spd(&rnea_d.dtau_dqdd, n)?;
        let m_inv = invert_spd_from_chol(&l_chol, n);

        let mut dqdd_dq = [[0.0; MAX_DOF]; MAX_DOF];
        let mut dqdd_dqd = [[0.0; MAX_DOF]; MAX_DOF];
        for i in 0..n {
            for j in 0..n {
                let mut sq = 0.0;
                let mut sqd = 0.0;
                for k in 0..n {
                    let mik = m_inv[i][k];
                    sq -= mik * rnea_d.dtau_dq[k][j];
                    sqd -= mik * rnea_d.dtau_dqd[k][j];
                }
                dqdd_dq[i][j] = sq;
                dqdd_dqd[i][j] = sqd;
            }
        }
        Ok(AbaDerivativesStack { qdd, dqdd_dq, dqdd_dqd, dqdd_dtau: m_inv })
    }

    /// Analytical derivatives of ABA forward dynamics (Carpentier & Mansard 2018, Sec. IV):
    /// $\partial\ddot{q}/\partial q = -M^{-1}\partial\tau/\partial q$,
    /// $\partial\ddot{q}/\partial\dot{q} = -M^{-1}\partial\tau/\partial\dot{q}$,
    /// $\partial\ddot{q}/\partial\tau = M^{-1}$.
    pub fn aba_derivatives(
        &self,
        q: &[f64],
        qd: &[f64],
        tau: &[f64],
    ) -> Result<AbaDerivatives, String> {
        let d = self.aba_derivatives_stack(q, qd, tau)?;
        let n = self.joints.len();
        Ok(AbaDerivatives {
            qdd: d.qdd[..n].to_vec(),
            dqdd_dq: (0..n).map(|i| d.dqdd_dq[i][..n].to_vec()).collect(),
            dqdd_dqd: (0..n).map(|i| d.dqdd_dqd[i][..n].to_vec()).collect(),
            dqdd_dtau: (0..n).map(|i| d.dqdd_dtau[i][..n].to_vec()).collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_chain_6dof() -> SerialChain {
        let spec = r#"{
            "gravity": [0.0, 0.0, -9.81],
            "tcp_pos": [0.12, -0.04, 0.21],
            "tcp_rpy": [0.25, -0.30, 0.15],
            "joints": [
                {"name":"j1","type":"R","axis":[0.0, 0.0, 1.0],"pos":[0.0, 0.0, 0.25],"rpy":[0.1, -0.2, 0.3],"mass":3.0,"com":[0.02, -0.01, 0.10],"inertia":[[0.05,0.005,-0.002],[0.005,0.06,0.004],[-0.002,0.004,0.03]]},
                {"name":"j2","type":"R","axis":[0.0, 1.0, 0.0],"pos":[0.10, 0.05, 0.18],"rpy":[-0.3, 0.4, -0.1],"mass":2.4,"com":[0.18, 0.02, -0.03],"inertia":[0.03, 0.07, 0.06]},
                {"name":"j3","type":"P","axis":[0.2, 0.3, 0.9],"pos":[0.35, -0.05, 0.02],"rpy":[0.15, 0.25, -0.2],"mass":1.7,"com":[0.05, -0.04, 0.09],"inertia":[0.02, 0.025, 0.035]},
                {"name":"j4","type":"R","axis":[1.0, 0.2, -0.3],"pos":[0.04, 0.12, 0.28],"rpy":[-0.2, -0.35, 0.4],"mass":1.3,"com":[0.08, 0.01, 0.02],"inertia":[0.015, 0.02, 0.018]},
                {"name":"j5","type":"R","axis":[-0.2, 0.9, 0.3],"pos":[0.16, -0.03, 0.07],"rpy":[0.3, 0.1, -0.25],"mass":1.1,"com":[0.04, -0.02, 0.01],"inertia":[0.01, 0.012, 0.014]},
                {"name":"j6","type":"R","axis":[0.3, -0.2, 0.9],"pos":[0.09, 0.04, 0.05],"rpy":[-0.1, 0.2, 0.3],"mass":0.8,"com":[0.03, 0.01, 0.02],"inertia":[0.007, 0.008, 0.009]}
            ]
        }"#;
        SerialChain::from_json_str(spec).unwrap()
    }

    #[test]
    fn rnea_crba_aba_consistency() {
        let chain = sample_chain_6dof();
        let q = [0.35, -0.45, 0.12, 0.62, -0.28, 0.81];
        let qd = [1.1, -0.8, 0.4, -1.3, 0.9, -0.6];
        let qdd = [-2.1, 1.7, -0.9, 3.2, -1.5, 2.4];

        let tau_rnea = chain.rnea(&q, &qd, &qdd).unwrap();
        let m = chain.crba(&q).unwrap();
        let h = chain.rnea(&q, &qd, &[0.0; 6]).unwrap();

        for i in 0..6 {
            for j in 0..6 {
                assert!((m[i][j] - m[j][i]).abs() < 1e-13, "M symmetry violated at ({i},{j})");
            }
            let m_qdd_i: f64 = (0..6).map(|j| m[i][j] * qdd[j]).sum();
            assert!((tau_rnea[i] - (m_qdd_i + h[i])).abs() < 1e-12);
        }

        let qdd_aba = chain.aba(&q, &qd, &tau_rnea).unwrap();
        for i in 0..6 {
            assert!((qdd_aba[i] - qdd[i]).abs() < 1e-12, "ABA mismatch at {i}: {} vs {}", qdd_aba[i], qdd[i]);
        }

        // External TCP wrench consistency between RNEA and ABA
        let fk = chain.fk(&q).unwrap();
        let mut f_ext = vec![[0.0; 6]; 6];
        f_ext[5] = SerialChain::wrench_at_world_point(fk.tcp_pos, [12.0, -7.5, 19.0], [1.2, -0.8, 0.5]);
        let tau_ext = chain.rnea_with_ext(&q, &qd, &qdd, &f_ext).unwrap();
        let qdd_ext = chain.aba_with_ext(&q, &qd, &tau_ext, &f_ext).unwrap();
        for i in 0..6 {
            assert!((qdd_ext[i] - qdd[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn analytical_rnea_and_aba_derivatives_match_finite_diff() {
        let chain = sample_chain_6dof();
        let q = [0.35, -0.45, 0.12, 0.62, -0.28, 0.81];
        let qd = [1.1, -0.8, 0.4, -1.3, 0.9, -0.6];
        let qdd = [-2.1, 1.7, -0.9, 3.2, -1.5, 2.4];

        let derivs = chain.rnea_derivatives(&q, &qd, &qdd).unwrap();
        let eps = 1e-6;
        for k in 0..6 {
            let mut qp = q;
            let mut qm = q;
            qp[k] += eps;
            qm[k] -= eps;
            let tp = chain.rnea(&qp, &qd, &qdd).unwrap();
            let tm = chain.rnea(&qm, &qd, &qdd).unwrap();

            let mut qdp = qd;
            let mut qdm = qd;
            qdp[k] += eps;
            qdm[k] -= eps;
            let tdp = chain.rnea(&q, &qdp, &qdd).unwrap();
            let tdm = chain.rnea(&q, &qdm, &qdd).unwrap();

            for i in 0..6 {
                let fd_q = (tp[i] - tm[i]) / (2.0 * eps);
                let fd_qd = (tdp[i] - tdm[i]) / (2.0 * eps);
                assert!(
                    (derivs.dtau_dq[i][k] - fd_q).abs() < 1e-6,
                    "dtau/dq[{i},{k}]: {} vs FD {fd_q}",
                    derivs.dtau_dq[i][k]
                );
                assert!(
                    (derivs.dtau_dqd[i][k] - fd_qd).abs() < 1e-6,
                    "dtau/dqd[{i},{k}]: {} vs FD {fd_qd}",
                    derivs.dtau_dqd[i][k]
                );
            }
        }

        // ABA forward dynamics derivatives
        let tau = [4.0, -3.5, 2.2, -1.8, 1.1, -0.9];
        let aba_d = chain.aba_derivatives(&q, &qd, &tau).unwrap();
        for k in 0..6 {
            let mut qp = q;
            let mut qm = q;
            qp[k] += eps;
            qm[k] -= eps;
            let ap = chain.aba(&qp, &qd, &tau).unwrap();
            let am = chain.aba(&qm, &qd, &tau).unwrap();

            let mut qdp = qd;
            let mut qdm = qd;
            qdp[k] += eps;
            qdm[k] -= eps;
            let adp = chain.aba(&q, &qdp, &tau).unwrap();
            let adm = chain.aba(&q, &qdm, &tau).unwrap();

            for i in 0..6 {
                let fd_q = (ap[i] - am[i]) / (2.0 * eps);
                let fd_qd = (adp[i] - adm[i]) / (2.0 * eps);
                assert!((aba_d.dqdd_dq[i][k] - fd_q).abs() < 1e-6);
                assert!((aba_d.dqdd_dqd[i][k] - fd_qd).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn jacobian_and_drift_accel_match_finite_diff() {
        let chain = sample_chain_6dof();
        let q = [0.25, -0.55, 0.10, 0.42, -0.38, 0.71];
        let qd = [0.8, -0.6, 0.3, -0.9, 0.5, -0.4];
        let j = chain.task_jacobian(&q).unwrap();
        let eps = 1e-6;
        for k in 0..6 {
            let mut qp = q;
            let mut qm = q;
            qp[k] += eps;
            qm[k] -= eps;
            let fp = chain.fk(&qp).unwrap();
            let fm = chain.fk(&qm).unwrap();
            let dp = scale3(sub3(fp.tcp_pos, fm.tcp_pos), 1.0 / (2.0 * eps));
            let dw = scale3(so3_log(mat3_mul(fp.tcp_rot, mat3_t(fm.tcp_rot))), 1.0 / (2.0 * eps));
            for r in 0..3 {
                assert!((j.cols[k][r] - dp[r]).abs() < 1e-7);
                assert!((j.cols[k][r + 3] - dw[r]).abs() < 1e-7);
            }
        }

        let jdot_qd = chain.classical_tcp_drift_accel(&q, &qd).unwrap();
        let mut qp = [0.0; 6];
        let mut qm = [0.0; 6];
        for i in 0..6 {
            qp[i] = q[i] + eps * qd[i];
            qm[i] = q[i] - eps * qd[i];
        }
        let jp = chain.task_jacobian(&qp).unwrap();
        let jm = chain.task_jacobian(&qm).unwrap();
        for r in 0..6 {
            let fd: f64 = (0..6).map(|k| ((jp.cols[k][r] - jm.cols[k][r]) / (2.0 * eps)) * qd[k]).sum();
            assert!((jdot_qd[r] - fd).abs() < 1e-6);
        }
    }

    #[test]
    fn inertia_validation_rejects_asymmetric_or_indefinite() {
        let base = SerialChain::preset("Planar 2R", 2).unwrap();
        let mut asym = base.joints.clone();
        asym[0].inertia_com[0][1] = 0.01;
        asym[0].inertia_com[1][0] = -0.01;
        assert!(SerialChain::new(asym, I3, [0.4, 0.0, 0.0], [0.0, 0.0, -9.81], vec![0.0; 2]).is_err());

        let mut indef = base.joints.clone();
        indef[0].inertia_com = [[0.01, 0.03, 0.0], [0.03, 0.05, 0.0], [0.0, 0.0, 0.05]];
        assert!(SerialChain::new(indef, I3, [0.4, 0.0, 0.0], [0.0, 0.0, -9.81], vec![0.0; 2]).is_err());
    }

    #[test]
    fn transform_spatial_inertia_and_bias_drift_match_reference() {
        let chain = sample_chain_6dof();
        let q = [0.25, -0.45, 0.12, 0.52, -0.28, 0.71];
        let qd = [0.9, -0.7, 0.3, -1.1, 0.6, -0.4];
        let fk = chain.fk(&q).unwrap();

        for i in 1..6 {
            let x = &fk.x_i_p[i];
            let im = &chain.spatial_inertias[i];
            let fast = transform_spatial_inertia(x, im);
            let ref_m = mat6_mul(&mat6_t(x), &mat6_mul(im, x));
            for r in 0..6 {
                for c in 0..6 {
                    assert!((fast[r][c] - ref_m[r][c]).abs() < 1e-13);
                }
            }
        }

        let (tau_fast, drift_fast) = chain.rnea_bias_and_tcp_drift_from_fk(&fk, &qd);
        let tau_ref = chain.rnea(&q, &qd, &[0.0; 6]).unwrap();
        let drift_ref = chain.classical_tcp_drift_accel_from_fk(&fk, &qd);
        for i in 0..6 {
            assert!((tau_fast[i] - tau_ref[i]).abs() < 1e-12);
            assert!((drift_fast[i] - drift_ref[i]).abs() < 1e-12);
        }
    }
}
