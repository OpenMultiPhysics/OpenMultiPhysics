//! Pure-Rust hydroelastic pressure-patch contact (`hydroelastic_contact`).
//!
//! Computes smooth, patch-integrated contact wrenches between rigid bodies represented by
//! analytical 3D Signed Distance Fields (`Box`, `Sphere`, `Cylinder`, `Capsule`, `Plane`,
//! analytical helical ISO-metric `ThreadedScrew`) or narrow-band voxelized mesh SDFs
//! (`SparseVoxelSdf` / `VoxelGrid` constructed from any closed `TriSurf` mesh).
//!
//! # Governing Equations (SI units)
//! * **Hydroelastic pressure field** (Elandt et al. 2019; Masterjohn et al. 2022):
//!   $$p(\mathbf{x}) = E_h \, \frac{\max(0,\, -\phi(\mathbf{x}))}{d_{\mathrm{ref}}} \quad [\mathrm{Pa}]$$
//! * **Hunt & Crossley (1975) contact dissipation**:
//!   $$\dot{\delta}_n = -\mathbf{v}_{\mathrm{rel}} \cdot \hat{\mathbf{n}}, \qquad
//!     p_{\mathrm{eff}} = p \, \max\!\big(0,\, 1 + d \cdot \dot{\delta}_n\big) \quad [\mathrm{Pa}]$$
//! * **Surface-patch quadrature & regularized Coulomb friction**:
//!   $$\mathbf{F}_n = \sum_i p_{\mathrm{eff},i}\, A_{\mathrm{eff},i}\, \hat{\mathbf{n}}_i, \qquad
//!     \mathbf{F}_t = \sum_i -\mu\, p_{\mathrm{eff},i}\, A_{\mathrm{eff},i}\,
//!     \tanh\!\left(\frac{\|\mathbf{v}_{t,i}\|}{v_\varepsilon}\right)\hat{\mathbf{v}}_{t,i}$$
//! * **Exact action–reaction closure**:
//!   $$\mathbf{F}_A + \mathbf{F}_B = \mathbf{0}, \qquad \mathbf{M}_A^{(O)} + \mathbf{M}_B^{(O)} = \mathbf{0}.$$
//!
//! # References
//! - Elandt, R., Drumwright, E., Sherman, M., & Ruina, A. (2019). *A pressure field model for fast,
//!   robust approximation of net contact force and moment between nominally rigid objects*. IEEE/RSJ IROS.
//! - Masterjohn, J., Guoy, D., Shepherd, J., & Castro, A. (2022). *Velocity level approximation of
//!   pressure field contact patches*. IEEE Robot. Autom. Lett. 7(4), 11593–11600.
//! - Hunt, K. H., & Crossley, F. R. E. (1975). *Coefficient of restitution interpreted as damping
//!   in vibroimpact*. ASME J. Appl. Mech. 42(2), 440–445.
//! - Jacobson, A., Kavan, L., & Sorkine-Hornung, O. (2013). *Robust inside-outside segmentation
//!   using generalized winding numbers*. ACM Trans. Graph. 32(4).

pub mod contact;
pub mod link;
pub mod sdf;

use crate::assemble::P;
use crate::library::{
    Cat, CompDef, Dim, Domain, InterfaceDef, Side, choice, int, interface, num, text, vec3,
};
use crate::model::{Project, StudyKind};
use crate::validate::Issue;
use sdf::norm3;

/// Component kind identifier for hydroelastic pressure-patch contact.
pub const HYDROELASTIC: &str = "hydroelastic_contact";

/// Available geometry choices for `shape_a` and `shape_b`.
pub const SHAPES: &[&str] = &[
    "FromGeom",
    "Box",
    "Sphere",
    "Cylinder",
    "Capsule",
    "Plane",
    "ThreadedBolt",
    "ThreadedNut",
];

/// Shapes requiring explicit `dims_*` vector input (all except `FromGeom`).
const EXPLICIT_SHAPES: &[&str] = &[
    "Box",
    "Sphere",
    "Cylinder",
    "Capsule",
    "Plane",
    "ThreadedBolt",
    "ThreadedNut",
];

/// Result channels emitted by `hydroelastic_contact`: `(name, unit)`.
pub const CHANNELS: &[(&str, &str)] = &[
    ("fn", "N"),
    ("ft", "N"),
    ("fx", "N"),
    ("fy", "N"),
    ("fz", "N"),
    ("tx", "N·m"),
    ("ty", "N·m"),
    ("tz", "N·m"),
    ("patch_area", "m²"),
    ("peak_pressure", "Pa"),
    ("max_penetration", "m"),
];

/// Control-signal outputs of `hydroelastic_contact`: `(interface_name, result_channel_name)`.
pub const SIGNALS: &[(&str, &str)] = &[
    ("fn", "fn"),
    ("ft", "ft"),
    ("fx", "fx"),
    ("fy", "fy"),
    ("fz", "fz"),
    ("patch_area", "patch_area"),
    ("peak_pressure", "peak_pressure"),
    ("max_penetration", "max_penetration"),
];

/// Returns `true` if `kind` belongs to the `hydroelastic` module.
pub fn is_hydroelastic(kind: &str) -> bool {
    kind == HYDROELASTIC
}

/// Result channels `(name, unit)` for a component kind in this module.
pub fn channel_names(kind: &str) -> &'static [(&'static str, &'static str)] {
    if kind == HYDROELASTIC {
        CHANNELS
    } else {
        &[]
    }
}

/// Control-signal output mappings `(interface_name, result_channel_name)`.
pub fn signal_outputs(kind: &str) -> &'static [(&'static str, &'static str)] {
    if kind == HYDROELASTIC {
        SIGNALS
    } else {
        &[]
    }
}

/// Resolves a `Domain::Signal` output interface on `hydroelastic_contact` to its result channel name.
pub fn signal_channel(kind: &str, iface: &str) -> Option<&'static str> {
    signal_outputs(kind)
        .iter()
        .find(|(i, _)| *i == iface)
        .map(|(_, c)| *c)
}

/// Returns `true` when `name` refers to world ground.
pub fn is_ground_name(name: &str) -> bool {
    let t = name.trim();
    t.is_empty() || t.eq_ignore_ascii_case("ground")
}

/// Library definitions for `hydroelastic_contact`.
pub fn defs() -> Vec<CompDef> {
    let mut interfaces: Vec<InterfaceDef> = Vec::with_capacity(SIGNALS.len());
    for (sig, _) in SIGNALS {
        interfaces.push(interface(sig, Domain::Signal, true, Side::Right));
    }
    vec![CompDef {
        kind: HYDROELASTIC,
        name: "Hydroelastic Contact",
        dim: Dim::D3,
        cat: Cat::Connection,
        also: &[],
        icon: "⛨",
        chrono: "Pure-Rust hydroelastic SDF + surface-patch quadrature (Chrono body accumulators)",
        description: "Models compliant surface-patch contact between two rigid bodies (or ground) using analytical 3D Signed Distance Fields (Box, Sphere, Cylinder, Capsule, Plane, analytical helical ISO-metric ThreadedBolt / ThreadedNut) or narrow-band voxelized SDFs built from bound CAD/STL triangle meshes ('FromGeom'). Integrates hydroelastic pressure p = E_h·max(0, −φ)/d_ref with Hunt–Crossley normal dissipation and tanh-regularized Coulomb friction over adaptive clipped contact triangles, closing linear and angular momentum balances identically across body A and body B.",
        interfaces,
        params: vec![
            text("body_a", "Body A component name", "Bodies", "")
                .help("Exact component name of rigid body A (or 'ground'). Net contact force/torque channels fx..tz report the wrench acting on body A (with equal and opposite reaction on body B)."),
            text("body_b", "Body B component name", "Bodies", "ground")
                .help("Exact component name of rigid body B (or 'ground')."),
            choice("shape_a", "Shape A", "Geometry A", SHAPES, "FromGeom")
                .help("SDF geometry of body A. 'FromGeom' extracts the primitive or builds a SparseVoxelSdf from body A's visual/CAD mesh."),
            vec3("dims_a", "Dimensions A", "Geometry A", "m", [0.1, 0.1, 0.1])
                .when("shape_a", EXPLICIT_SHAPES)
                .help("Box: half-extents [hx, hy, hz]. Sphere: [r, 0, 0]. Cylinder / Capsule: [r, half_h, 0]. Plane: outward normal [nx, ny, nz]. ThreadedBolt / ThreadedNut: [major_r, minor_r, length]."),
            num("plane_offset_a", "Plane offset A", "Geometry A", "m", 0.0)
                .when("shape_a", &["Plane"])
                .help("Signed plane offset d in x·n <= d (local body A frame)."),
            choice("shape_b", "Shape B", "Geometry B", SHAPES, "Plane")
                .help("SDF geometry of body B. 'FromGeom' extracts the primitive or builds a SparseVoxelSdf from body B's visual/CAD mesh."),
            vec3("dims_b", "Dimensions B", "Geometry B", "m", [0.0, 0.0, 1.0])
                .when("shape_b", EXPLICIT_SHAPES)
                .help("Box: half-extents [hx, hy, hz]. Sphere: [r, 0, 0]. Cylinder / Capsule: [r, half_h, 0]. Plane: outward normal [nx, ny, nz]. ThreadedBolt / ThreadedNut: [major_r, minor_r, length]."),
            num("plane_offset_b", "Plane offset B", "Geometry B", "m", 0.0)
                .when("shape_b", &["Plane"])
                .help("Signed plane offset d in x·n <= d (local body B frame)."),
            num("hydro_modulus", "Hydroelastic modulus E_h", "Contact", "Pa", 1.0e6)
                .help("Elastic contact modulus E_h [Pa] in p(x) = E_h·max(0, −φ(x)) / d_ref."),
            num("d_ref", "Reference thickness d_ref (0 = auto)", "Contact", "m", 0.0)
                .help("Compliant layer reference thickness d_ref [m]. Values <= 0 automatically adopt the smaller finite body half-thickness."),
            num("dissipation", "Hunt–Crossley dissipation d", "Contact", "s/m", 0.2)
                .help("Hunt–Crossley nonlinear damping factor d [s/m] in p_eff = p·max(0, 1 + d·v_approach)."),
            num("friction", "Coulomb friction μ", "Contact", "-", 0.3)
                .help("Tangential Coulomb sliding friction coefficient μ >= 0 [-]."),
            num("v_eps", "Friction regularization v_eps", "Contact", "m/s", 1.0e-3)
                .help("Velocity transition scale v_eps > 0 [m/s] of tanh(||v_t|| / v_eps) tangential friction."),
            num("pitch", "Thread pitch P", "Threads", "m", 0.003)
                .help("Helical lead / pitch P [m] used when shape_a or shape_b is ThreadedBolt or ThreadedNut."),
            int("samples", "Quadrature density", "Numericals", 16)
                .help("Surface quadrature mesh density (higher values increase patch resolution on curved surfaces and threads)."),
        ],
    }]
}

fn validate_shape(
    shape: &str,
    dims: [f64; 3],
    pitch: f64,
    side_label: &str,
    out: &mut Vec<Issue>,
    c_id: u32,
) {
    let err = |out: &mut Vec<Issue>, msg: String| {
        out.push(Issue {
            error: true,
            comp: Some(c_id),
            conn: None,
            msg,
        })
    };
    let warn = |out: &mut Vec<Issue>, msg: String| {
        out.push(Issue {
            error: false,
            comp: Some(c_id),
            conn: None,
            msg,
        })
    };
    match shape {
        "FromGeom" => {}
        "Box" => {
            if dims[0] <= 0.0 || dims[1] <= 0.0 || dims[2] <= 0.0 {
                err(out, format!("{side_label}: Box half-extents must all be > 0 m"));
            }
        }
        "Sphere" => {
            if dims[0] <= 0.0 {
                err(out, format!("{side_label}: Sphere radius dims[0] must be > 0 m"));
            }
        }
        "Cylinder" => {
            if dims[0] <= 0.0 || dims[1] <= 0.0 {
                err(
                    out,
                    format!("{side_label}: Cylinder radius dims[0] and half-height dims[1] must be > 0 m"),
                );
            }
        }
        "Capsule" => {
            if dims[0] <= 0.0 || dims[1] < 0.0 {
                err(
                    out,
                    format!("{side_label}: Capsule radius dims[0] must be > 0 m and half-height dims[1] >= 0 m"),
                );
            }
        }
        "Plane" => {
            if norm3(dims) < 1e-12 {
                warn(
                    out,
                    format!("{side_label}: Plane normal dims is zero (defaults to [0, 0, 1])"),
                );
            }
        }
        "ThreadedBolt" | "ThreadedNut" => {
            if dims[0] <= 0.0 || dims[1] <= 0.0 || dims[0] <= dims[1] {
                err(
                    out,
                    format!("{side_label}: {shape} dims=[major_r, minor_r, length] requires major_r > minor_r > 0 m"),
                );
            }
            if dims[2] <= 0.0 {
                err(out, format!("{side_label}: {shape} length dims[2] must be > 0 m"));
            }
            if pitch <= 0.0 {
                err(out, format!("{side_label}: {shape} requires pitch > 0 m"));
            }
        }
        other => err(out, format!("{side_label}: unknown shape '{other}'")),
    }
}

/// Validates all `hydroelastic_contact` components in `p`.
pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    for c in p.components.iter().filter(|c| is_hydroelastic(&c.kind)) {
        let pp = P {
            comp: c,
            project: p,
            case: 0,
        };
        let err = |out: &mut Vec<Issue>, msg: String| {
            out.push(Issue {
                error: true,
                comp: Some(c.id),
                conn: None,
                msg,
            })
        };
        let warn = |out: &mut Vec<Issue>, msg: String| {
            out.push(Issue {
                error: false,
                comp: Some(c.id),
                conn: None,
                msg,
            })
        };

        if p.study.kind != StudyKind::Transient {
            warn(
                out,
                format!("only active in Transient studies (ignored in {:?}): switch to a Transient study to include hydroelastic contact", p.study.kind),
            );
        }

        let ba_raw = pp.text("body_a");
        let bb_raw = pp.text("body_b");
        let ba = ba_raw.trim();
        let bb = bb_raw.trim();

        if !is_ground_name(ba) && !p.components.iter().any(|o| o.name == ba) {
            err(out, format!("body_a '{ba}' was not found in the model"));
        }
        if !is_ground_name(bb) && !p.components.iter().any(|o| o.name == bb) {
            err(out, format!("body_b '{bb}' was not found in the model"));
        }
        if is_ground_name(ba) && is_ground_name(bb) {
            warn(
                out,
                "both body_a and body_b are ground: contact exerts no load on any moving body".into(),
            );
        } else if !is_ground_name(ba) && ba == bb {
            err(out, format!("body_a and body_b cannot be the same body '{ba}'"));
        }

        let sa = pp.choice("shape_a");
        let sb = pp.choice("shape_b");
        let pitch = pp.num("pitch").unwrap_or(0.003);
        if let Ok(da) = pp.vec3("dims_a") {
            validate_shape(&sa, da, pitch, "shape_a", out, c.id);
        }
        if let Ok(db) = pp.vec3("dims_b") {
            validate_shape(&sb, db, pitch, "shape_b", out, c.id);
        }
        if sa == "Plane" && sb == "Plane" {
            warn(
                out,
                "both shape_a and shape_b are infinite Planes: contact pair produces zero force".into(),
            );
        }

        if let Ok(eh) = pp.num("hydro_modulus")
            && eh <= 0.0
        {
            err(out, "hydro_modulus must be > 0 Pa: set a positive elastic contact modulus (e.g. 1e6 Pa)".into());
        }
        if let Ok(dr) = pp.num("d_ref")
            && dr < 0.0
        {
            err(out, "d_ref must be >= 0 m (0 = auto): set a non-negative thickness or 0 for automatic".into());
        }
        if let Ok(d) = pp.num("dissipation")
            && d < 0.0
        {
            err(out, "dissipation must be >= 0 s/m: set a non-negative Hunt–Crossley damping factor".into());
        }
        if let Ok(mu) = pp.num("friction")
            && mu < 0.0
        {
            err(out, "friction must be >= 0: set a non-negative Coulomb friction coefficient".into());
        }
        if let Ok(ve) = pp.num("v_eps")
            && ve <= 0.0
        {
            err(out, "v_eps must be > 0 m/s: set a small positive friction regularization velocity (e.g. 1e-3 m/s)".into());
        }
        if let Ok(n) = pp.int("samples") {
            if n < 4 {
                err(out, "samples must be >= 4: increase quadrature density to at least 4 (recommended 12–24)".into());
            } else if n < 6 {
                warn(out, "samples < 6 may under-resolve curved contact patches: increase quadrature density to >= 6".into());
            }
        }
    }
}

// ------------------------------------------------------------------ unit tests

#[cfg(test)]
mod tests {
    use super::contact::{BodyKin, HydroContactParams, eval_hydroelastic_pair};
    use super::sdf::{
        HydroSdf, SparseVoxelSdf, add3, build_box_surface_mesh, build_icosphere_surface_mesh,
        cross3, norm3, qnorm,
    };
    use crate::assemble::TriSurf;
    use std::f64::consts::{PI, TAU};
    use std::sync::Arc;

    #[test]
    fn action_reaction_force_and_moment_conservation() {
        let box_sdf = HydroSdf::Box {
            half: [0.20, 0.15, 0.10],
        };
        let sph_sdf = HydroSdf::Sphere { r: 0.18 };
        let cyl_sdf = HydroSdf::Cylinder {
            r: 0.12,
            half_h: 0.16,
        };
        let bolt_sdf = HydroSdf::ThreadedScrew {
            major_r: 0.010,
            minor_r: 0.008376,
            pitch: 0.003,
            length: 0.020,
            is_internal: false,
        };
        let nut_sdf = HydroSdf::ThreadedScrew {
            major_r: 0.010,
            minor_r: 0.008376,
            pitch: 0.003,
            length: 0.012,
            is_internal: true,
        };

        let qa = qnorm([0.2f64.cos(), 0.1, 0.2, 0.3]);
        let qb = qnorm([0.35f64.cos(), -0.2, 0.1, -0.15]);
        let kin_a = BodyKin {
            pos: [0.30, -0.20, 0.40],
            quat: qa,
            vel: [0.2, -0.1, -0.5],
            angvel: [1.0, -0.5, 2.0],
        };
        let kin_b = BodyKin {
            pos: [0.35, -0.18, 0.62],
            quat: qb,
            vel: [-0.3, 0.4, 0.2],
            angvel: [-0.5, 1.2, -0.8],
        };
        let params = HydroContactParams {
            hydro_modulus: 1.5e6,
            d_ref: 0.0,
            dissipation: 0.25,
            friction: 0.35,
            v_eps: 1e-3,
            max_adapt: 2,
        };

        // Pair 1: Box vs Sphere
        let ev1 = eval_hydroelastic_pair(&box_sdf, None, &kin_a, &sph_sdf, None, &kin_b, &params, 16);
        assert!(ev1.fn_sum > 10.0, "expected active contact on Box-Sphere");
        let f_sum1 = add3(ev1.force_a, ev1.force_b);
        let m_a1 = add3(cross3(kin_a.pos, ev1.force_a), ev1.torque_a);
        let m_b1 = add3(cross3(kin_b.pos, ev1.force_b), ev1.torque_b);
        let m_sum1 = add3(m_a1, m_b1);
        assert!(norm3(f_sum1) < 1e-12, "F_A + F_B = {:?}", f_sum1);
        assert!(norm3(m_sum1) < 1e-12, "M_A + M_B = {:?}", m_sum1);

        // Pair 2: Cylinder vs Box
        let ev2 = eval_hydroelastic_pair(&cyl_sdf, None, &kin_a, &box_sdf, None, &kin_b, &params, 16);
        assert!(ev2.fn_sum > 1.0, "expected active contact on Cylinder-Box");
        let f_sum2 = add3(ev2.force_a, ev2.force_b);
        let m_sum2 = add3(
            add3(cross3(kin_a.pos, ev2.force_a), ev2.torque_a),
            add3(cross3(kin_b.pos, ev2.force_b), ev2.torque_b),
        );
        assert!(norm3(f_sum2) < 1e-12, "Cylinder-Box F_A + F_B = {:?}", f_sum2);
        assert!(norm3(m_sum2) < 1e-12, "Cylinder-Box M_A + M_B = {:?}", m_sum2);

        // Pair 3: ThreadedBolt vs ThreadedNut with axial & angular velocity
        let kin_bolt = BodyKin {
            pos: [0.1, -0.05, 0.2],
            quat: qa,
            vel: [0.0, 0.0, 0.0],
            angvel: [0.0, 0.0, 0.0],
        };
        let offset_z = super::sdf::qrot(qa, [0.0, 0.0, -0.0001]);
        let kin_nut = BodyKin {
            pos: add3(kin_bolt.pos, offset_z),
            quat: qa,
            vel: [0.01, -0.02, 0.005],
            angvel: [0.0, 0.0, 1.5],
        };
        let ev3 = eval_hydroelastic_pair(
            &bolt_sdf,
            None,
            &kin_bolt,
            &nut_sdf,
            None,
            &kin_nut,
            &params,
            24,
        );
        assert!(ev3.fn_sum > 1.0, "expected active contact on Bolt-Nut");
        let f_sum3 = add3(ev3.force_a, ev3.force_b);
        let m_sum3 = add3(
            add3(cross3(kin_bolt.pos, ev3.force_a), ev3.torque_a),
            add3(cross3(kin_nut.pos, ev3.force_b), ev3.torque_b),
        );
        assert!(norm3(f_sum3) < 1e-12, "Bolt-Nut F_A + F_B = {:?}", f_sum3);
        assert!(norm3(m_sum3) < 1e-12, "Bolt-Nut M_A + M_B = {:?}", m_sum3);
    }

    #[test]
    fn box_on_plane_uniform_pressure_and_dissipation() {
        let hx = 0.25;
        let hy = 0.15;
        let hz = 0.10;
        let area_exact = 4.0 * hx * hy;
        let delta = 0.004;
        let eh = 2.0e6;
        let d_ref = hz;
        let fn_theory = eh * (delta / d_ref) * area_exact;

        let plane_sdf = HydroSdf::Plane {
            normal: [0.0, 0.0, 1.0],
            offset: 0.0,
        };
        let box_sdf = HydroSdf::Box {
            half: [hx, hy, hz],
        };
        let kin_plane = BodyKin::default();
        let kin_box = BodyKin {
            pos: [0.0, 0.0, hz - delta],
            ..Default::default()
        };
        let params = HydroContactParams {
            hydro_modulus: eh,
            d_ref,
            dissipation: 0.5,
            friction: 0.3,
            v_eps: 1e-3,
            max_adapt: 2,
        };

        // Static contact: exact F_n, exact patch_area, zero tilt torque
        let ev = eval_hydroelastic_pair(&box_sdf, None, &kin_box, &plane_sdf, None, &kin_plane, &params, 12);
        assert!(
            (ev.force_a[2] - fn_theory).abs() / fn_theory < 1e-12,
            "Box F_z = {}, expected {}",
            ev.force_a[2],
            fn_theory
        );
        assert!(
            (ev.patch_area - area_exact).abs() / area_exact < 1e-12,
            "patch_area = {}, expected {}",
            ev.patch_area,
            area_exact
        );
        assert!(norm3(ev.torque_a) < 1e-11, "unexpected tilt torque {:?}", ev.torque_a);

        // Symmetry check when Plane is A and Box is B
        let ev_swapped =
            eval_hydroelastic_pair(&plane_sdf, None, &kin_plane, &box_sdf, None, &kin_box, &params, 12);
        assert!(
            (ev_swapped.force_b[2] - fn_theory).abs() / fn_theory < 1e-12,
            "swapped Box F_z = {}, expected {}",
            ev_swapped.force_b[2],
            fn_theory
        );

        // Hunt-Crossley dissipation check: approaching increases force, fast separation clamps to 0
        let kin_approach = BodyKin {
            vel: [0.0, 0.0, -1.0],
            ..kin_box
        };
        let ev_app = eval_hydroelastic_pair(
            &box_sdf,
            None,
            &kin_approach,
            &plane_sdf,
            None,
            &kin_plane,
            &params,
            12,
        );
        assert!(
            (ev_app.force_a[2] - 1.5 * fn_theory).abs() / (1.5 * fn_theory) < 1e-12,
            "approach F_z = {}, expected {}",
            ev_app.force_a[2],
            1.5 * fn_theory
        );

        let kin_rebound_fast = BodyKin {
            vel: [0.0, 0.0, 3.0], // 1 + 0.5 * (-3.0) = -0.5 -> clamped to 0
            ..kin_box
        };
        let ev_sep = eval_hydroelastic_pair(
            &box_sdf,
            None,
            &kin_rebound_fast,
            &plane_sdf,
            None,
            &kin_plane,
            &params,
            12,
        );
        assert!(
            ev_sep.force_a[2].abs() < 1e-12 && ev_sep.force_a[2] >= 0.0,
            "unilateral tension should clamp to 0, got {}",
            ev_sep.force_a[2]
        );

        // Lateral sliding friction check: F_x = -mu * F_n * tanh(v_x / v_eps)
        let vx = 0.002;
        let kin_slide = BodyKin {
            vel: [vx, 0.0, 0.0],
            ..kin_box
        };
        let ev_slide = eval_hydroelastic_pair(
            &box_sdf,
            None,
            &kin_slide,
            &plane_sdf,
            None,
            &kin_plane,
            &params,
            12,
        );
        let fx_expected = -params.friction * fn_theory * (vx / params.v_eps).tanh();
        assert!(
            (ev_slide.force_a[0] - fx_expected).abs() < 1e-9,
            "sliding F_x = {}, expected {}",
            ev_slide.force_a[0],
            fx_expected
        );
        // Bottom-face friction creates reaction torque tau_y = -hz * F_x about box center
        assert!(
            (ev_slide.torque_a[1] - (-hz * fx_expected)).abs() < 1e-9,
            "sliding tau_y = {}, expected {}",
            ev_slide.torque_a[1],
            -hz * fx_expected
        );
    }

    #[test]
    fn sphere_on_plane_circular_patch_and_monotonic_pressure() {
        let r = 0.5;
        let eh = 2.0e6;
        let plane_sdf = HydroSdf::Plane {
            normal: [0.0, 0.0, 1.0],
            offset: 0.0,
        };
        let sph_sdf = HydroSdf::Sphere { r };
        let kin_plane = BodyKin::default();
        let params = HydroContactParams {
            hydro_modulus: eh,
            d_ref: r,
            dissipation: 0.0,
            friction: 0.0,
            v_eps: 1e-3,
            max_adapt: 3,
        };

        let mut prev_area = 0.0;
        let mut prev_pmax = 0.0;
        for &delta in &[0.005, 0.010, 0.020] {
            let kin_sph = BodyKin {
                pos: [0.0, 0.0, r - delta],
                ..Default::default()
            };
            let ev = eval_hydroelastic_pair(
                &sph_sdf,
                None,
                &kin_sph,
                &plane_sdf,
                None,
                &kin_plane,
                &params,
                16,
            );
            let area_cap = TAU * r * delta;
            let area_proj = PI * (2.0 * r * delta - delta * delta);
            let err_cap = (ev.patch_area - area_cap).abs() / area_cap;
            let err_proj = (ev.patch_area - area_proj).abs() / area_proj;
            assert!(
                err_cap < 0.03,
                "delta={delta}: area={} vs 2piRd={} (err={:.2}%)",
                ev.patch_area,
                area_cap,
                err_cap * 100.0
            );
            assert!(
                err_proj < 0.02,
                "delta={delta}: area={} vs proj={} (err={:.2}%)",
                ev.patch_area,
                area_proj,
                err_proj * 100.0
            );
            let p_theory = eh * (delta / r);
            assert!(
                (ev.peak_pressure - p_theory).abs() / p_theory < 0.02,
                "delta={delta}: pmax={} vs theory={}",
                ev.peak_pressure,
                p_theory
            );
            assert!(ev.patch_area > prev_area);
            assert!(ev.peak_pressure > prev_pmax);
            assert!(ev.force_a[0].abs() < 1e-8 && ev.force_a[1].abs() < 1e-8);
            prev_area = ev.patch_area;
            prev_pmax = ev.peak_pressure;
        }
    }

    #[test]
    fn threaded_nut_on_bolt_screw_mechanical_advantage_and_smoothness() {
        let major_r = 0.010;
        let minor_r = 0.008376;
        let pitch = 0.003;
        let bolt_len = 0.024;
        let nut_len = 0.012;
        let rm = 0.5 * (major_r + minor_r);
        let tan_lam = pitch / (TAU * rm);
        let lam = tan_lam.atan();

        let bolt_sdf = HydroSdf::ThreadedScrew {
            major_r,
            minor_r,
            pitch,
            length: bolt_len,
            is_internal: false,
        };
        let nut_sdf = HydroSdf::ThreadedScrew {
            major_r,
            minor_r,
            pitch,
            length: nut_len,
            is_internal: true,
        };

        let dz = 0.0001;
        let kin_bolt = BodyKin::default();
        let cos30 = (30.0f64.to_radians()).cos();

        for &mu in &[0.0, 0.1, 0.2] {
            let params = HydroContactParams {
                hydro_modulus: 1.0e7,
                d_ref: major_r - minor_r,
                dissipation: 0.0,
                friction: mu,
                v_eps: 1e-4,
                max_adapt: 1,
            };
            let kin_nut = BodyKin {
                pos: [0.0, 0.0, -dz],
                angvel: [0.0, 0.0, 1.0],
                ..Default::default()
            };
            let ev = eval_hydroelastic_pair(
                &bolt_sdf,
                None,
                &kin_bolt,
                &nut_sdf,
                None,
                &kin_nut,
                &params,
                24,
            );
            let fz = ev.force_b[2];
            let tau_drive = -ev.torque_b[2];
            assert!(fz > 50.0, "expected strong axial thread load, got {fz}");
            let ratio = tau_drive / fz;
            let theory_v = rm * (lam + (mu / cos30).atan()).tan();
            let theory_sq = rm * (lam + mu.atan()).tan();
            let rel_v = (ratio - theory_v).abs() / theory_v;
            assert!(
                rel_v < 0.05,
                "mu={mu}: tau/Fz={ratio:.6} vs V30={theory_v:.6} (sq={theory_sq:.6}), rel={:.2}%",
                rel_v * 100.0
            );
            if mu == 0.0 {
                assert!(
                    (ratio - theory_sq).abs() / theory_sq < 0.02,
                    "frictionless screw should match P/(2pi) closely: {ratio} vs {theory_sq}"
                );
            }
        }

        // Odd-pitch-count nut regression test (length = 3 * pitch = 0.009 m):
        // ensures surface mesh turn phase matches eval_threaded_screw_sdf regardless of length.
        let nut_odd_sdf = HydroSdf::ThreadedScrew {
            major_r,
            minor_r,
            pitch,
            length: 0.009,
            is_internal: true,
        };
        let params_odd = HydroContactParams {
            hydro_modulus: 4.0e6,
            d_ref: 0.0,
            dissipation: 4.0,
            friction: 0.15,
            v_eps: 1e-4,
            max_adapt: 2,
        };
        let kin_nut_odd = BodyKin {
            pos: [0.0, 0.0, -0.00009],
            vel: [0.0, 0.0, 2.0 * pitch],
            angvel: [0.0, 0.0, 2.0 * TAU],
            ..Default::default()
        };
        let ev_odd = eval_hydroelastic_pair(
            &nut_odd_sdf,
            None,
            &kin_nut_odd,
            &bolt_sdf,
            None,
            &kin_bolt,
            &params_odd,
            16,
        );
        assert!(
            ev_odd.max_penetration < 0.00015,
            "odd-pitch nut mesh must stay phase-aligned with bolt SDF (pen={})",
            ev_odd.max_penetration
        );
        assert!(
            (ev_odd.force_a[2] - 49.0).abs() < 8.0,
            "expected ~49 N axial support on nut at z=-0.09 mm, got {}",
            ev_odd.force_a[2]
        );
        let ratio_odd = (-ev_odd.torque_a[2]) / ev_odd.force_a[2];
        let theory_odd = rm * (lam + (0.15f64 / cos30).atan()).tan();
        assert!(
            (ratio_odd - theory_odd).abs() / theory_odd < 0.04,
            "odd-pitch tau/Fz={ratio_odd:.6} vs V30={theory_odd:.6}"
        );

        // Helical rotational smoothness test (no triangle snagging across full revolution)
        let params_smooth = HydroContactParams {
            hydro_modulus: 1.0e7,
            d_ref: major_r - minor_r,
            dissipation: 0.0,
            friction: 0.1,
            v_eps: 1e-4,
            max_adapt: 1,
        };
        let mut fz_vals = Vec::new();
        for step in 0..8 {
            let theta = TAU * (step as f64) / 8.0;
            // Advance nut synchronously along helix (z = -dz + P/(2pi)*theta) -> constant flank engagement!
            let z_sync = -dz + (pitch / TAU) * theta;
            let kin_nut = BodyKin {
                pos: [0.0, 0.0, z_sync],
                quat: [(0.5 * theta).cos(), 0.0, 0.0, (0.5 * theta).sin()],
                angvel: [0.0, 0.0, 1.0],
                vel: [0.0, 0.0, pitch / TAU],
            };
            let ev = eval_hydroelastic_pair(
                &bolt_sdf,
                None,
                &kin_bolt,
                &nut_sdf,
                None,
                &kin_nut,
                &params_smooth,
                24,
            );
            fz_vals.push(ev.force_b[2]);
        }
        let f_min = fz_vals.iter().copied().fold(f64::INFINITY, f64::min);
        let f_max = fz_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let f_mean = fz_vals.iter().sum::<f64>() / (fz_vals.len() as f64);
        assert!(
            (f_max - f_min) / f_mean < 0.03,
            "helical contact should stay smooth under rotation: min={f_min}, max={f_max}"
        );
    }

    #[test]
    fn voxel_grid_trilinear_sdf_accuracy_on_cube_and_sphere() {
        // 1. Triangulated Cube via TriSurf
        let half = [0.5, 0.5, 0.5];
        let cube_mesh = build_box_surface_mesh(half, 1);
        let cube_surf = TriSurf {
            verts: cube_mesh
                .verts
                .iter()
                .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
                .collect(),
            tris: cube_mesh.tris,
        };
        let vg_cube = SparseVoxelSdf::from_tri_surf(&cube_surf, 24, None).unwrap();
        let box_sdf = HydroSdf::Box { half };
        for p in [
            [0.1, -0.1, 0.2],
            [0.4, 0.0, 0.0],
            [0.49, 0.2, -0.3],
            [0.52, -0.1, 0.05],
        ] {
            let v_phi = vg_cube.eval(p);
            let e_phi = box_sdf.eval(p);
            assert!(
                (v_phi - e_phi).abs() / 0.5 < 0.01,
                "cube p={p:?}: voxel={v_phi}, exact={e_phi}"
            );
        }

        // 2. Triangulated Sphere via TriSurf (narrow-band sparse bricks)
        let r = 0.5;
        let sph_mesh = build_icosphere_surface_mesh(r, 3);
        let sph_surf = TriSurf {
            verts: sph_mesh
                .verts
                .iter()
                .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
                .collect(),
            tris: sph_mesh.tris,
        };
        let vg_sph = SparseVoxelSdf::from_tri_surf(&sph_surf, 36, Some(0.2)).unwrap();
        let (alloc_bricks, total_bricks) = vg_sph.brick_counts();
        assert!(
            alloc_bricks < total_bricks,
            "narrow-band sparse grid should skip far bricks ({alloc_bricks}/{total_bricks})"
        );
        let sph_sdf = HydroSdf::Sphere { r };
        for p in [
            [0.48, 0.0, 0.0],
            [0.35, -0.25, 0.10],
            [-0.42, 0.15, 0.12],
            [0.54, 0.0, 0.0],
        ] {
            let (v_phi, v_grad) = vg_sph.eval_grad(p);
            let (e_phi, e_grad) = sph_sdf.eval_grad(p);
            let rel_err = (v_phi - e_phi).abs() / r;
            assert!(
                rel_err < 0.01,
                "sphere p={p:?}: voxel={v_phi}, exact={e_phi}, rel_err={:.3}%",
                rel_err * 100.0
            );
            let grad_dot = super::sdf::dot3(v_grad, e_grad);
            assert!(
                grad_dot > 0.98,
                "sphere gradient alignment at {p:?}: dot={grad_dot}, vg={v_grad:?}, ex={e_grad:?}"
            );
            assert!(
                (vg_sph.eval_val(p) - v_phi).abs() < 1e-14,
                "eval_val mismatch at {p:?}"
            );
        }

        // Deep interior point in an Interior brick (band=0.08 < 0.5): must return exact BVH
        // signed distance & radial outward normal rather than flat (-band, [0, 0, 1]).
        let vg_thin_band = SparseVoxelSdf::from_tri_surf(&sph_surf, 32, Some(0.08)).unwrap();
        let p_deep = [0.15, -0.10, 0.05];
        let (d_val, d_grad) = vg_thin_band.eval_grad(p_deep);
        let (e_val, e_grad) = sph_sdf.eval_grad(p_deep);
        assert!(
            (d_val - e_val).abs() / r < 0.01,
            "deep interior distance: got {d_val} vs exact {e_val}"
        );
        assert!(
            super::sdf::dot3(d_grad, e_grad) > 0.99,
            "deep interior normal: got {d_grad:?} vs exact {e_grad:?}"
        );
        assert!((vg_thin_band.eval_val(p_deep) - d_val).abs() < 1e-14);

        // Far exterior point in an Exterior(lb) brick: must preserve conservative 1-Lipschitz lower bound
        let p_far = [1.5, 0.0, 0.0];
        let phi_far = vg_thin_band.eval_val(p_far);
        let phi_far_exact = sph_sdf.eval(p_far);
        assert!(
            phi_far > 0.5 && phi_far <= phi_far_exact + 1e-6,
            "exterior lower bound {phi_far} vs exact {phi_far_exact}"
        );
        let _ = Arc::new(vg_sph);
    }

    #[test]
    fn analytical_screw_grad_matches_finite_difference() {
        for &is_internal in &[false, true] {
            let sdf = HydroSdf::ThreadedScrew {
                major_r: 0.010,
                minor_r: 0.008376,
                pitch: 0.003,
                length: 0.012,
                is_internal,
            };
            let pts = [
                [0.0092, 0.0005, 0.0004],
                [0.0086, -0.0021, -0.0011],
                [0.0099, 0.0002, 0.00005],
                [0.0070, 0.0050, 0.0023],
                [0.0091, 0.0000, 0.0062],
                [0.0050, 0.0065, -0.0058],
            ];
            let eps = 1e-8;
            for p in pts {
                let (v, g) = sdf.eval_grad(p);
                let gx = (sdf.eval([p[0] + eps, p[1], p[2]]) - sdf.eval([p[0] - eps, p[1], p[2]])) / (2.0 * eps);
                let gy = (sdf.eval([p[0], p[1] + eps, p[2]]) - sdf.eval([p[0], p[1] - eps, p[2]])) / (2.0 * eps);
                let gz = (sdf.eval([p[0], p[1], p[2] + eps]) - sdf.eval([p[0], p[1], p[2] - eps])) / (2.0 * eps);
                let g_fd = super::sdf::unit3([gx, gy, gz]);
                assert!((v - sdf.eval(p)).abs() < 1e-14);
                let align = super::sdf::dot3(g, g_fd);
                assert!(
                    align > 0.9999,
                    "internal={is_internal} p={p:?}: analytic={g:?}, fd={g_fd:?}, dot={align}"
                );
            }
        }
    }

    #[test]
    fn thin_high_aspect_ratio_mesh_does_not_vanish_and_small_body_interior_tri_contact() {
        // 1. Thin plate 1.0 x 1.0 x 0.004 m at coarse resolution: must not vanish
        let half = [0.5, 0.5, 0.002];
        let plate_mesh = build_box_surface_mesh(half, 1);
        let vg_plate = SparseVoxelSdf::from_tri_mesh(&plate_mesh.verts, &plate_mesh.tris, 16, None).unwrap();
        let phi_center = vg_plate.eval_val([0.0, 0.0, 0.0]);
        assert!(
            (phi_center - (-0.002)).abs() < 1e-5,
            "thin plate center phi={phi_center}, expected -0.002"
        );
        let plate_sdf = HydroSdf::VoxelGrid(Arc::new(vg_plate));

        // 2. Small sphere poking into the interior centroid of a large triangle (max_adapt=0,
        // all 3 triangle vertices strictly outside the sphere: pa >= 0, pb >= 0, pc >= 0)
        let big_box_mesh = build_box_surface_mesh([0.5, 0.5, 0.5], 1);
        let small_sph = HydroSdf::Sphere { r: 0.22 };
        let kin_box = BodyKin::default();
        let kin_sph = BodyKin {
            // Centroid of one top-face triangle is (1/6, -1/6, 0.5); dz = 0.12 -> phi_c = -0.10,
            // while nearest triangle vertex is at dist ~ 0.486 > 0.22.
            pos: [1.0 / 6.0, -1.0 / 6.0, 0.62],
            ..Default::default()
        };
        let params = HydroContactParams {
            hydro_modulus: 1.0e6,
            d_ref: 0.05,
            dissipation: 0.0,
            friction: 0.0,
            v_eps: 1e-3,
            max_adapt: 0,
        };
        let pass = super::contact::eval_surface_against_sdf(
            &big_box_mesh,
            None,
            &kin_box,
            &small_sph,
            &kin_sph,
            0.05,
            &params,
        );
        assert!(
            pass.fn_sum > 10.0,
            "small sphere poking interior of coarse triangle must not be dropped (fn={})",
            pass.fn_sum
        );

        let tiny_sph = HydroSdf::Sphere { r: 0.05 };
        let ev_plate = eval_hydroelastic_pair(
            &plate_sdf,
            Some(&plate_mesh),
            &BodyKin::default(),
            &tiny_sph,
            None,
            &BodyKin {
                pos: [0.0, 0.0, 0.049],
                ..Default::default()
            },
            &HydroContactParams::default(),
            16,
        );
        assert!(ev_plate.fn_sum > 1.0, "expected active contact on thin plate");
    }
}
