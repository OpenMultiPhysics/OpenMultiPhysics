#![allow(unused_imports)]
use super::*;
use omp_core::fe::{BoolOp, Feature, Shape};
use omp_core::mag::link::MagInlineRegion;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

fn reg(id: u32, name: &str, material: &str, sigma: Option<f64>, features: Vec<Feature>) -> MagInlineRegion {
    MagInlineRegion {
        id: Some(id),
        name: name.into(),
        material: material.into(),
        features,
        sigma,
        j_src: None,
        pm_dir: None,
        bh_points: None,
        use_total_potential: None,
    }
}

fn disc(r: f64, op: BoolOp) -> Feature {
    Feature { op, shape: Shape::Circle { center: [0.0, 0.0], r } }
}

/// Field regulation around a straight wire: a point field probe feeds an integral controller that sets the wire current.
/// Parameters: copper wire of radius 5 mm in an air disc of radius 0.15 m (A_z = 0 on the rim), probe on the +x axis
/// at r = 30 mm, set-point B_y = 1 mT, integral gain 2.25e7 A/(T s), 2 ms control step.
/// Analytic check: B_phi = mu0 I / (2 pi r) (exact for a circular outer boundary), so the loop settles at
/// I = 2 pi r B_sp / mu0 = 150 A with a discrete loop gain of 0.3 per step.
pub fn build() -> Project {
    let mut b = B::new(
        "Field regulation through a probe signal (2D planar magnetostatics + control)",
        "A 5 mm radius copper wire (1 m deep) in an air disc of radius 0.15 m with A_z = 0 on its rim (Tri6, 6 mm, Magnetostatic solve at every control step) carries a current set by a signal actuator. The 'out' interface of a field probe at r = 30 mm on the +x axis (component By) is wired to the measurement input of a gain-scheduled PID block used as a pure integral controller (K_i = 2.25·10⁷ A/(T·s)); the set-point is a constant 1 mT from a gain block. Analytic check: B_φ = μ₀ I / (2π r) is exact for a circular outer boundary, so the loop settles at I = 2π r B_sp / μ₀ = 150 A (K = μ₀ / (2π r) = 6.667 µT/A, loop gain 0.3 per 2 ms step).",
    );

    let (a, r_box) = (0.005, 0.15);
    let regions = vec![
        reg(0, "air", "Air", None, vec![disc(r_box, BoolOp::Union), disc(a, BoolOp::Subtract)]),
        reg(1, "wire", "Copper", Some(0.0), vec![disc(a, BoolOp::Union)]),
    ];
    let dom = b.add(
        "mag_domain_2d",
        "WireDomain",
        300.0,
        180.0,
        &[
            ("formulation", ch("Magnetostatic")),
            ("depth", n(1.0)),
            ("elem", ch("Tri6")),
            ("size", n(0.006)),
            ("air_bc", ch("Dirichlet A=0")),
        ],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());
    let w = b.add(
        "mag_winding",
        "Wire",
        100.0,
        180.0,
        &[
            ("region", txt("wire")),
            ("type", ch("Stranded")),
            ("turns", i(1)),
            ("polarity", i(1)),
            ("i_src", f(FnSpec::Const { v: 0.0 })),
        ],
    );
    let probe = b.add("mag_field_probe", "Probe", 300.0, 340.0, &[("pos", v3(0.03, 0.0, 0.0)), ("component", ch("By"))]);
    let sp = b.add("ctl_gain", "Setpoint", 500.0, 60.0, &[("gain", n(0.0)), ("bias", n(1.0e-3))]);
    let regu = b.add(
        "ctl_pid_gs",
        "Regulator",
        700.0,
        200.0,
        &[
            ("sched_pts", txt("0, 1")),
            ("kp_pts", txt("0, 0")),
            ("ki_pts", txt("2.25e7, 2.25e7")),
            ("kd_pts", txt("0, 0")),
            ("kd_tau", n(0.0)),
            ("u_min", n(-1000.0)),
            ("u_max", n(1000.0)),
        ],
    );
    let act = b.add("ctl_actuator", "Drive", 900.0, 200.0, &[("target", txt("Wire | i_src"))]);

    b.con(w, "domain", dom, "domain");
    b.con(probe, "domain", dom, "domain");
    b.con(probe, "out", regu, "meas");
    b.con(sp, "out", regu, "sp");
    b.con(regu, "out", act, "in");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.06;
    s.dt = 2.0e-3;
    s.out_dt = 2.0e-3;
    s.gravity = [0.0; 3];
    b.p
}
