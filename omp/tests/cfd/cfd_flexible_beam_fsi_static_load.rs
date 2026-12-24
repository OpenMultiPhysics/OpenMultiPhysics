//! Fluid loads on a flexible FE part (detailed, element-wise immersed-boundary coupling): a clamped plate in a steady
//! stream. The nodal loads that the markers give the beam must add up to the force the lattice reports, the clamp must
//! carry that force, and the tip must bend like a cantilever under that load.
//!
//! Model: a thin Euler-beam plate (L = 40 mm along y, thickness 0.5 mm, span 1 m = the depth of the 2D lattice,
//! E = 2e7 Pa, rho = 1000 kg/m^3), clamped at its lower end in a 2D channel of air (0.4 x 0.16 m, flow +x at 0.15 m/s,
//! no-slip walls above and below, `omp-lbm` D2Q9, 1.25 mm cells). The plate stands across the flow (Re_L ~ 400, a
//! separated, unsteady wake), so the load is a time mean over t = 3 ... 6 s. The beam is stiff: its first bending
//! frequency (3.52 sqrt(E I / (m L^4)) ~ 45 rad/s) is far above the shedding frequency (~3 rad/s), so it follows the
//! load quasi-statically and the mean tip deflection is the deflection under the mean load.
//!   * clamp: the reaction of the support is the opposite of the mean fluid force F ('drag' of the body); the clamped
//!     node's own share of the load goes straight into the support without passing the element (one half element of 40
//!     = 1.25 %), hence 0.2 % (measured 0.06 %).
//!   * tip: for the load q(s) of a flat plate normal to the stream, roughly uniform in s (the two edges separate the
//!     flow symmetrically), delta = F L^3 / (8 E I) with I = span t^3 / 12. A load concentrated at the tip would give
//!     F L^3 / (3 E I) (2.7 times more) and one at the root nothing, so the value discriminates a lost moment (loads on
//!     the wrong nodes, torque lost) from a correct transfer; tolerance 5 % for the symmetric pressure-profile shape
//!     deviation from uniform load (measured −3.1 %).
//!   * linear range: delta / L ~ 1e-3, so the cantilever formula applies.
//! Skipped without `omp-lbm` or a compute device.

use crate::common::*;
use omp::library::Domain;

#[test]
fn clamped_plate_in_a_stream_bends_like_a_cantilever_under_the_lattice_force() {
    if !crate::common::require_lbm() {
        return;
    }
    let (len, thick, span, e_mod) = (0.04_f64, 0.0005_f64, 1.0_f64, 2.0e7_f64);
    let mut b = B::new("Clamped plate in a stream", "");
    let dom = b.add(
        "cfd_domain",
        "Channel",
        560.0,
        300.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(320)),
            ("u_inf", f(FnSpec::Const { v: 0.15 })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("bc_y", ch("No-slip walls")),
            ("fsi", ch(omp::cfd::defs::FSI_MODES[0])),
            ("frame_px", i(160)),
        ],
    );
    b.set_geom(dom, rect_asset("Channel", [0.0, 0.0], [0.4, 0.16], 0.0));
    let plate = b.add(
        "fe_line",
        "Plate",
        160.0,
        300.0,
        &[
            ("element", ch("Euler beam")),
            ("section", ch("Rectangular")),
            ("wy", n(thick)),
            ("wz", n(span)),
            // the thickness lies along x, the flow direction: the plate bends in the plane of the lattice
            ("ydir", v3(1.0, 0.0, 0.0)),
            ("E", n(e_mod)),
            ("nu", n(0.3)),
            ("rho", n(1000.0)),
            ("beta", n(1e-4)),
        ],
    );
    b.set_geom(
        plate,
        line_asset(
            vec![[0.0, -0.5 * len, 0.0], [0.0, 0.5 * len, 0.0]],
            vec![GeomInterfaceDef {
                name: "all nodes".into(),
                entity_kind: GeomEntityKind::Point,
                selectors: vec![GeomSelector::All],
                surface_only: true,
                frame_axis: None,
                default_domain: Some(Domain::Mech),
            }],
            0.001,
        ),
    );
    b.fix(plate, "end A", 40.0, 300.0);
    let fsi = b.add(
        "cfd_body",
        "Plate flow",
        360.0,
        200.0,
        &[
            ("coupling", ch(omp::cfd::defs::COUPLINGS[1])),
            ("spacing", n(0.7)),
            ("relax", n(1.0)),
            ("a_ref", n(len * span)),
        ],
    );
    b.con(fsi, "body", plate, "all nodes");
    b.con(fsi, "domain", dom, "objects");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 6.0;
    p.study.dt = 2.5e-3;
    p.study.out_dt = 0.02;
    p.study.substeps.mode = omp::model::SteppingMode::Fixed;
    p.study.integrator = Integrator::Hht;
    p.study.solver_qr = false;
    let support = p.components.iter().find(|c| c.kind == "fixed_support").unwrap().name.clone();
    let r = run(&p, 0);
    let t = &r.time;
    let k0 = t.iter().position(|x| *x >= 3.0).unwrap();
    let mean = |comp: &str, name: &str| {
        let v = channel(&r, comp, name);
        v[k0..].iter().sum::<f64>() / (v.len() - k0) as f64
    };
    let f_drag = mean("Plate flow", "drag");
    let f_clamp = mean(&support, "reaction Fx");
    let tip = mean("Plate flow", "max. displacement");
    // plate across the stream: a drag of order C_d q L span with C_d ~ 2 (0.5 * 1.204 * 0.15^2 * 0.04 * 2 ~ 1e-3 N)
    // drag coefficient of the plate (flat plate across the stream, Hoerner: C_d = 1.98 unbounded, higher in the 25 %
    // blocked channel)
    let q_dyn = 0.5 * 1.204 * 0.15 * 0.15;
    measure("plate_drag_coefficient", f_drag / (q_dyn * len * span), 1.98);
    measure("clamp_reaction_vs_drag", -f_clamp, f_drag);
    assert!(f_drag > 3e-4 && f_drag < 4e-3, "mean drag {f_drag} N outside the range of a flat plate across the stream");
    // Blockage can only raise the drag of the plate above the unbounded value: C_d >= 1.98 (Hoerner). The measured
    // C_d is 3.76, 1.9 times the unbounded value for a 25 % blocked, no-slip channel at Re_L ~ 400 (reported, not
    // asserted beyond the lower bound).
    assert!(f_drag / (q_dyn * len * span) > 1.98, "plate C_d = {} below the unbounded 1.98", f_drag / (q_dyn * len * span));
    // the clamp carries the fluid load (action = reaction); measured 0.056 %, 0.2 % allows for the root half element
    assert!((f_clamp + f_drag).abs() < 0.002 * f_drag, "clamp reaction {f_clamp} N vs drag {f_drag} N");
    // cantilever under that load (symmetric pressure profile deviates ~3% from uniform load F L^3 / (8 E I))
    let i_sec = span * thick.powi(3) / 12.0;
    let delta_uniform = f_drag * len.powi(3) / (8.0 * e_mod * i_sec);
    let delta_tip_load = f_drag * len.powi(3) / (3.0 * e_mod * i_sec);
    assert!(tip < delta_tip_load, "tip deflection {tip} m exceeds the limit {delta_tip_load} m of a load at the tip");
    measure("tip_vs_uniform_load_cantilever", tip, delta_uniform);
    assert_abs_below(
        tip / delta_uniform,
        1.0,
        0.05,
        &format!("tip deflection vs F L^3 / (8 E I) [m] for the measured drag {f_drag} N"),
    );
    assert!(tip / len < 5e-3, "outside the linear range: delta / L = {}", tip / len);
}
