#![allow(unused_imports)]
use super::*;
use crate::fe::{BoolOp, ElemShape, Feature, Shape};
use crate::mag::link::MagInlineRegion;
use crate::model::{Case, CaseParam, FnSpec, Integrator, Project, StudyKind, Value};

fn reg(name: &str, material: &str, sigma: Option<f64>, features: Vec<Feature>) -> MagInlineRegion {
    MagInlineRegion {
        id: None,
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

fn rect(cx: f64, cy: f64, w: f64, h: f64) -> Feature {
    Feature { op: BoolOp::Union, shape: Shape::Rect { center: [cx, cy], size: [w, h], angle: 0.0 } }
}

/// 2D axisymmetric induction hardening (`mag_domain_axi`, quadratic `Tri6` transient MQS)
/// coupled to Curie-point thermal cutback (`el_thermostat`), a 3D thermo-elastic steel workpiece
/// (`fe_solid`, `Hexa 8 (corotational)`), and a spray-quench CHT loop (`th_flow`/`th_convection`).
///
/// Analytic checks:
/// - Cylindrical steel workpiece ($R_b = 25\,\text{mm}, h_b = 100\,\text{mm}, \sigma = 2.0\times 10^6\,\text{S/m}$,
///   paramagnetic $\mu_r = 1$ above Curie) driven by a 40-turn coaxial coil at $f = 100\,\text{Hz}$:
///   skin depth is $\delta = \sqrt{1/(\pi f \mu_0 \sigma)} = 35.6\,\text{mm}$, well resolved by the
///   $6\,\text{mm}$ quadratic `Tri6` mesh ($h/\delta = 0.17 \ll 1.5$, zero skin-depth warning).
/// - Parametric cases compare sub-Curie preheating (`v_coil = 400 V`) against full austenitizing
///   induction power (`v_coil = 900 V`), where eddy-current Joule losses drive `SkinLayer` up to the
///   Curie cutback threshold ($T_{\text{Curie}} = 1043.15\,\text{K}$), conduct into the 3D thermo-elastic
///   steel shaft (causing measurable axial/radial thermal expansion), and then rapidly spray-quench
///   after $t = 0.25\,\text{s}$ below $M_s = 593.15\,\text{K}$.
pub fn build() -> Project {
    let mut b = B::new(
        "Moving-coil induction hardening - Curie cutback and spray-quench CHT",
        "2D axisymmetric Transient MQS induction hardening (`mag_domain_axi`, quadratic Tri6 elements, \
         6 mm mesh) coupled two-way to a Curie-point cutback switch (`el_thermostat`), a 3D thermo-elastic \
         AISI 1045 steel shaft block (`fe_solid`, Hexa 8 corotational, 40 × 40 × 100 mm, 4 elements through \
         thickness), and a water spray-quench CHT loop. A 100 Hz AC supply (`[v_coil]` = 400 V or 900 V) \
         energizes a 40-turn coaxial induction coil (`mag_winding`, r ∈ [30, 40] mm) surrounding the \
         conducting cylindrical steel workpiece (R_b = 25 mm, h_b = 100 mm, σ = 2.0×10⁶ S/m, μ_r = 1 \
         paramagnetic). Computed 2D axisymmetric eddy-current Joule losses flow directly through \
         `InductionDomain | heat` into the surface `SkinLayer` thermal mass, which conducts into the \
         3D thermo-elastic workpiece and feeds back to `CurieCutback` (opens at T_Curie = 1043.15 K, \
         re-engages below Ac1 = 1000.15 K). At t = 0.25 s, a 24 L/min water spray-quench jet activates \
         (h = 8000 W/(m²·K)), cooling the heated skin rapidly past Ms = 593.15 K. Analytic checks: \
         skin depth at 100 Hz is δ = √(1/(π·f·μ₀·σ)) = 35.6 mm (5.9× element size, cleanly resolved on \
         Tri6); quadratic Tri6 resolves on-axis B_z via L'Hôpital's rule; eddy power scales as V_coil², \
         so the 900 V case reaches the Curie cutback plateau before quenching while the 400 V case stays \
         below Curie.",
    );

    b.note(
        40.0,
        -50.0,
        "Top: 100 Hz AC coil + Curie thermostat -> 2D axi Tri6 MQS domain (real eddy heating). Bottom: SkinLayer thermal feedback + spray-quench CHT -> 3D thermo-elastic SteelShaft.",
    );

    // ------------------------------------------------------------------ 2D axisymmetric MQS induction domain + electrical drive
    let regions = vec![
        reg("air", "Air", Some(0.0), vec![rect(0.0375, 0.0, 0.075, 0.150)]),
        reg("billet", "Air", Some(2.0e6), vec![rect(0.0125, 0.0, 0.025, 0.100)]),
        reg("coil", "Air", Some(0.0), vec![rect(0.035, 0.0, 0.010, 0.080)]),
    ];

    let src = b.add(
        "el_vsource",
        "RfSupply",
        40.0,
        100.0,
        &[
            ("wave", ch("Sine")),
            ("amp", Value::Param("v_coil".into())),
            ("freq", n(100.0)),
            ("phase", n(0.0)),
        ],
    );
    let curie_sw = b.add(
        "el_thermostat",
        "CurieCutback",
        200.0,
        100.0,
        &[
            ("action", ch("Opens on rising temperature")),
            ("T_hi", n(1043.15)),
            ("T_lo", n(1000.15)),
            ("latch", Value::Bool(false)),
            ("r_on", n(0.05)),
            ("r_off", n(1e6)),
        ],
    );
    let gnd = b.add("el_ground", "GND", 200.0, 220.0, &[]);

    let coil = b.add(
        "mag_winding",
        "InductorCoil",
        380.0,
        100.0,
        &[
            ("region", txt("coil")),
            ("type", ch("Stranded")),
            ("turns", i(40)),
            ("polarity", i(1)),
            ("r_dc", n(0.05)),
        ],
    );
    let dom = b.add(
        "mag_domain_axi",
        "InductionDomain",
        560.0,
        100.0,
        &[
            ("formulation", ch("Transient (MQS)")),
            ("elem", ch("Tri6")),
            ("size", n(0.006)),
            ("air_bc", ch("Dirichlet A=0")),
        ],
    );
    b.p.comp_mut(dom).unwrap().mag_regions = Some(serde_json::to_string(&regions).unwrap());

    let p_skin = b.add(
        "mag_field_probe",
        "SkinEddyProbe",
        740.0,
        60.0,
        &[("pos", v3(0.023, 0.0, 0.0)), ("component", ch("Jz"))],
    );
    let p_axis = b.add(
        "mag_field_probe",
        "AxisBProbe",
        740.0,
        160.0,
        &[("pos", v3(0.002, 0.0, 0.0)), ("component", ch("Bz"))],
    );

    b.con(src, "p", curie_sw, "p");
    b.con(curie_sw, "n", coil, "p");
    b.con(coil, "n", gnd, "p");
    b.con(src, "n", gnd, "p");
    b.con(coil, "domain", dom, "domain");
    b.con(p_skin, "domain", dom, "domain");
    b.con(p_axis, "domain", dom, "domain");

    // ------------------------------------------------------------------ Skin thermal node + 3D thermo-elastic steel workpiece
    let skin_node = b.add("th_mass", "SkinLayer", 460.0, 300.0, &[("c", n(20.0)), ("T0", n(293.15))]);
    let contact = b.add(
        "th_conduction",
        "SkinContact",
        640.0,
        300.0,
        &[("mode", ch("Thermal resistance")), ("r", n(0.05))],
    );
    let shaft = b.add(
        "fe_solid",
        "SteelShaft",
        820.0,
        300.0,
        &[
            ("physics", ch("Thermo-elastic (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("E", n(2.05e11)),
            ("nu", n(0.29)),
            ("rho", n(7850.0)),
            ("k", n(42.0)),
            ("cp", n(500.0)),
            ("alpha", n(1.2e-5)),
            ("T0", n(293.15)),
            ("gravity", Value::Bool(false)),
        ],
    );
    b.set_geom_mesh(
        shaft,
        solid_box_asset(
            [0.0, 0.0, 0.0],
            [0.10, 0.04, 0.04],
            vec![
                plane_iface("skin", [0.0, 0.0, 0.04], [0.0, 0.0, 1.0]),
                plane_iface("quench", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ],
            0.01,
        ),
        ElemShape::Hex8,
        0.01,
        0.01,
        1.3,
    );
    b.fix(shaft, "quench", 1000.0, 220.0);
    let air = b.add("th_convection", "AirAmbient", 1000.0, 320.0, &[("h", n(20.0)), ("Tf", fc(293.15))]);
    b.con(air, "surface", shaft, "quench");
    let surf_probe = b.add("point_probe", "SurfaceProbe", 1000.0, 420.0, &[]);
    b.con(surf_probe, "at", shaft, "skin");

    // ------------------------------------------------------------------ Water spray-quench CHT activating at t = 0.25 s
    let quench_speed = FnSpec::Table {
        pts: vec![[0.0, 0.0], [0.24, 0.0], [0.26, 1.0], [0.50, 1.0]],
    };
    let spray_tank = b.add("th_mass", "QuenchReservoir", 240.0, 480.0, &[("c", n(5.0e6)), ("T0", n(293.15))]);
    let spray_film = b.add("th_mass", "SprayFilm", 560.0, 480.0, &[("c", n(30.0)), ("T0", n(293.15))]);
    let spray_flow = b.add(
        "th_flow",
        "SprayJet",
        400.0,
        430.0,
        &[("q", n(24.0)), ("speed", f(quench_speed)), ("rho", n(1000.0)), ("cp", n(4180.0))],
    );
    let spray_ret = b.add(
        "th_flow",
        "QuenchReturn",
        400.0,
        540.0,
        &[("same_as", txt("SprayJet")), ("rho", n(1000.0)), ("cp", n(4180.0))],
    );
    let spray_conv = b.add("th_convection", "QuenchHTC", 560.0, 380.0, &[("h", n(8000.0)), ("area", n(0.004))]);
    let rad = b.add(
        "th_radiation",
        "SurfaceRad",
        240.0,
        340.0,
        &[("emissivity", n(0.8)), ("area", n(0.004)), ("Tenv", fc(293.15))],
    );

    b.con(dom, "heat", skin_node, "node");
    b.con(curie_sw, "heat", skin_node, "node");
    b.con(rad, "surface", skin_node, "node");
    b.con(contact, "a", skin_node, "node");
    b.con(contact, "b", shaft, "skin");
    b.con(spray_conv, "surface", skin_node, "node");
    b.con(spray_conv, "fluid", spray_film, "node");
    b.con(spray_flow, "in", spray_tank, "node");
    b.con(spray_flow, "out", spray_film, "node");
    b.con(spray_ret, "in", spray_film, "node");
    b.con(spray_ret, "out", spray_tank, "node");

    b.p.cases.cases = vec![
        Case { name: "Sub-Curie preheat (400 V coil)".into(), active: true },
        Case { name: "Hardening + Curie cutback (900 V coil)".into(), active: true },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "v_coil".into(),
        unit: "V".into(),
        description: "100 Hz induction coil supply peak voltage".into(),
        values: vec![400.0, 900.0],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 0.50;
    s.dt = 1e-3;
    s.out_dt = 5e-3;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 20;
    s.tol = 1e-6;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    b.p
}
