//! The model check names the problem for misuse of the magnetics kinds: each bad model below must produce an issue
//! (an error or a warning, as stated) whose text contains the quoted fragment, so that a user or the assistant can
//! fix it. Structural check of `omp::validate::validate` (magnetics rules in `mag::link::validate`), no numerical
//! reference. The fragments are the messages of those checks. A well-formed neighbour of each case, built the same
//! way, must not trigger the message.

use crate::common::*;
use omp::validate::validate;

/// Fails unless the check of `p` has an issue (an error when `error`, else a warning) containing `needle`.
fn expect(what: &str, p: &Project, error: bool, needle: &str) {
    let issues = validate(p);
    assert!(
        issues.iter().any(|i| i.error == error && i.msg.contains(needle)),
        "{what}: expected {} containing '{needle}', got {:#?}",
        if error { "an error" } else { "a warning" },
        issues
            .iter()
            .map(|i| format!("{}{}", if i.error { "[error] " } else { "[warning] " }, i.msg))
            .collect::<Vec<_>>()
    );
}

/// Fails if the check of `p` has any issue containing `needle`.
fn expect_absent(what: &str, p: &Project, needle: &str) {
    let issues = validate(p);
    assert!(
        !issues.iter().any(|i| i.msg.contains(needle)),
        "{what}: unexpected issue containing '{needle}': {:#?}",
        issues.iter().map(|i| i.msg.clone()).collect::<Vec<_>>()
    );
}

fn wire(p: &mut Project, a: (u32, &str), b: (u32, &str)) {
    assert!(p.connect(a, b), "cannot connect {}.{} to {}.{}", a.0, a.1, b.0, b.1);
}

/// Source - gap - reference loop of the 0D network, the gap given by `gap_params`.
fn network(gap_params: &[(&str, Value)], with_ref: bool) -> Project {
    let mut b = B::new("0D network", "");
    let mmf =
        b.add("mag_mmf", "Winding", 0.0, 0.0, &[("mode", ch("Imposed MMF")), ("mmf", f(FnSpec::Const { v: 100.0 }))]);
    let gap = b.add("mag_reluctance", "Gap", 200.0, 0.0, gap_params);
    b.con(mmf, "b", gap, "a");
    if with_ref {
        let gnd = b.add("mag_ground", "MagRef", 100.0, 100.0, &[]);
        b.con(gnd, "m", mmf, "a");
        b.con(gap, "b", gnd, "m");
    } else {
        b.con(gap, "b", mmf, "a");
    }
    b.p.study.kind = StudyKind::Transient;
    b.p
}

fn domain_3d(params: &[(&str, Value)], study: StudyKind) -> (B, u32) {
    let mut b = B::new("3D domain", "");
    let dom = b.add("mag_domain_3d", "Dom", 0.0, 0.0, params);
    b.p.study.kind = study;
    (b, dom)
}

#[test]
fn magnetics_model_check_names_each_misuse() {
    // A 0D island without a magnetic reference has no zero potential.
    expect(
        "no mag_ground",
        &network(&[("gap", n(1e-3)), ("area", n(1e-4))], false),
        true,
        "0D reluctance island has no Magnetic Reference (mag_ground)",
    );
    expect_absent(
        "with mag_ground",
        &network(&[("gap", n(1e-3)), ("area", n(1e-4))], true),
        "has no Magnetic Reference",
    );

    // Branch parameters that make the physics ill-defined.
    expect(
        "zero gap",
        &network(&[("gap", n(0.0)), ("area", n(1e-4))], true),
        true,
        "air gap and pole area must be positive",
    );
    expect(
        "zero pole area",
        &network(&[("gap", n(1e-3)), ("area", n(0.0))], true),
        true,
        "air gap and pole area must be positive",
    );
    expect(
        "zero direct reluctance",
        &network(&[("model", ch("Direct reluctance")), ("R_mag", n(0.0))], true),
        true,
        "reluctance R_mag must be positive",
    );
    expect_absent(
        "positive direct reluctance",
        &network(&[("model", ch("Direct reluctance")), ("R_mag", n(1e6))], true),
        "R_mag must be positive",
    );

    // 'shaft' and 'mech' of one reluctance branch are alternatives.
    {
        let mut p = network(&[("gap", n(1e-3)), ("area", n(1e-4))], true);
        let gap = p.components.iter().find(|c| c.name == "Gap").unwrap().id;
        let shaft = p.add("shaft", [300.0, 100.0]);
        let body = p.add("body", [300.0, 200.0]);
        wire(&mut p, (gap, "shaft"), (shaft, "shaft"));
        expect_absent("shaft only", &p, "wire either 'shaft' or 'mech'");
        wire(&mut p, (gap, "mech"), (body, "frame"));
        expect("shaft and mech", &p, true, "wire either 'shaft' or 'mech', not both");
    }

    // Core and winding parameters.
    {
        let mut b = B::new("core", "");
        let core = b.add("mag_core", "Core", 0.0, 0.0, &[("length", n(0.0)), ("area", n(1e-4))]);
        expect("core length", &b.p, true, "core length and area must be positive");
        b.p.set(core, "length", n(0.2));
        b.p.set(core, "k_stack", n(1.5));
        expect("stacking factor", &b.p, true, "stacking factor k_stack must lie in (0, 1]");
        b.p.set(core, "k_stack", n(0.95));
        expect_absent("valid core", &b.p, "stacking factor");
    }
    {
        let mut b = B::new("winding", "");
        let w = b.add("mag_winding", "Coil", 0.0, 0.0, &[("turns", i(0))]);
        expect("winding turns", &b.p, true, "winding turns must be positive");
        b.p.set(w, "turns", i(100));
        expect_absent("valid turns", &b.p, "winding turns must be positive");
        b.p.set(w, "type", ch("Solid conductor"));
        b.p.set(w, "sigma", n(0.0));
        expect("solid conductor", &b.p, true, "solid conductor winding requires positive conductivity");
    }

    // 0D branches and an FE domain on one magnetic node.
    {
        let mut b = B::new("mixed", "");
        let dom = b.add("mag_domain_2d", "Dom", 0.0, 0.0, &[]);
        let gnd = b.add("mag_ground", "MagRef", 100.0, 0.0, &[]);
        wire(&mut b.p, (gnd, "m"), (dom, "domain"));
        expect("0D and FE on one node", &b.p, true, "cannot mix 0D reluctance network pins and 2D/3D FE domain pins");
    }

    // A motion link serves one FE domain.
    {
        let mut b = B::new("two domains", "");
        let d1 = b.add("mag_domain_2d", "Dom1", 0.0, 0.0, &[]);
        let d2 = b.add("mag_domain_2d", "Dom2", 0.0, 200.0, &[]);
        let link = b.add("mag_motion_link", "Link", 200.0, 100.0, &[]);
        wire(&mut b.p, (link, "domain"), (d1, "domain"));
        expect_absent("one domain", &b.p, "more than one magnetic FE domain");
        wire(&mut b.p, (link, "domain"), (d2, "domain"));
        expect("two domains", &b.p, true, "is wired to more than one magnetic FE domain");
    }

    // 3D formulations.
    {
        let (b, _) =
            domain_3d(&[("solver", ch("Edge elements (H(curl) A-V)")), ("elem", ch("Tet10"))], StudyKind::Static);
        expect("edge elements on Tet10", &b.p, true, "3D H(curl) edge elements currently require Tet4 elements");
        let (b, _) =
            domain_3d(&[("solver", ch("Edge elements (H(curl) A-V)")), ("elem", ch("Tet4"))], StudyKind::Static);
        expect_absent("edge elements on Tet4", &b.p, "currently require Tet4");
    }
    {
        let (b, _) = domain_3d(
            &[("solver", ch("Scalar potential (φ_m/φ_r)")), ("formulation", ch("Time-harmonic (MQS)"))],
            StudyKind::Frequency,
        );
        expect(
            "scalar potential in a Frequency study",
            &b.p,
            false,
            "Scalar potential domains are skipped in Frequency studies",
        );
    }
    {
        // A Region / Mesh winding carries current only in the edge-element solver.
        let (mut b, dom) = domain_3d(&[("solver", ch("Scalar potential (φ_m/φ_r)"))], StudyKind::Static);
        let w = b.add("mag_winding", "Coil", 200.0, 0.0, &[("coil_shape", ch("Region / Mesh"))]);
        wire(&mut b.p, (w, "domain"), (dom, "domain"));
        expect(
            "Region winding on the scalar solver",
            &b.p,
            true,
            "Region / Mesh windings need the edge (vector potential) formulation in 3D",
        );
        b.p.set(dom, "solver", ch("Edge elements (H(curl) A-V)"));
        expect_absent("Region winding on the edge solver", &b.p, "need the edge (vector potential) formulation");
        b.p.set(w, "coil_shape", ch("Circular loop"));
        expect("analytic coil on the edge solver", &b.p, true, "a Biot-Savart source of the scalar potential solver");
    }
    {
        let (mut b, dom) = domain_3d(&[], StudyKind::Static);
        let probe = b.add("mag_field_probe", "Probe", 200.0, 0.0, &[("component", ch("Az"))]);
        wire(&mut b.p, (probe, "domain"), (dom, "domain"));
        expect(
            "Az probe in 3D",
            &b.p,
            true,
            "probe component 'Az' (vector potential) is defined only in 2D planar and axisymmetric magnetic domains",
        );
        b.p.set(probe, "component", ch("Bz"));
        expect_absent("Bz probe in 3D", &b.p, "probe component 'Az'");
    }

    // Study kinds that do not solve magnetics.
    {
        let mut b = B::new("modal", "");
        b.add("mag_domain_2d", "Dom", 0.0, 0.0, &[]);
        b.p.study.kind = StudyKind::Transient;
        expect_absent("transient study", &b.p, "Modal study skips magnetics solves");
        b.p.study.kind = StudyKind::Modal;
        expect("Modal study", &b.p, false, "Modal study skips magnetics solves");
    }

    // The heat interface of every FE domain kind and of the 0D branches takes a thermal node without a model-check error.
    {
        let mut b = B::new("heat wiring", "");
        for (kind, name, iface) in [
            ("mag_domain_2d", "Dom2", "heat"),
            ("mag_domain_axi", "DomAxi", "heat"),
            ("mag_domain_3d", "Dom3", "heat"),
            ("mag_core", "Core", "heat"),
            ("mag_pm", "Pm", "heat"),
            ("mag_mmf", "Winding", "heat"),
        ] {
            let c = b.add(kind, name, 0.0, 0.0, &[]);
            let node = b.add("th_mass", &format!("{name}Node"), 200.0, 0.0, &[]);
            wire(&mut b.p, (c, iface), (node, "node"));
        }
        let heat_errors: Vec<String> = validate(&b.p)
            .iter()
            .filter(|i| i.error && i.msg.to_lowercase().contains("heat"))
            .map(|i| i.msg.clone())
            .collect();
        assert!(heat_errors.is_empty(), "heat interfaces must accept thermal nodes: {heat_errors:?}");
    }
}
