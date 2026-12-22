//! The magnetic tools through the tool layer: `set_mag_regions` / `get_mag_regions` on a magnetic domain component, and
//! `get_mag_field_summary` on the saturable C-core example (`mag_c_core_reluctance`).
//!
//! Reference for the summary: Ampere's law around the magnetic circuit, sum(H_k l_k) = N I, and the uniform-field gap
//! relations (open textbook magnetic circuits). The example drives a 200-turn winding with 12 A (24 V / 2 Ohm), so the
//! magnetomotive force is 2400 A. The core length is 0.24 m, the gap is 1 mm over an area of 4e-4 m^2. With the
//! branch values the summary reports (core and gap field strengths) the law must close:
//! H_core x 0.24 + H_gap x 0.001 = 2400 A within 1e-4 (the field strengths are printed to 6+ digits). The gap holds
//! W_g = Phi^2 g / (2 mu0 A_g), and the force on the gap faces is F = W_g / g = B^2 A_g / (2 mu0); the gap flux density is
//! Phi / A_g. mu0 = 4 pi 1e-7 (the pre-2019 exact value differs from the CODATA value by 1e-10 relative).

use omp::mcp::tools::{Local, call_tool};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

fn call(l: &Local, tool: &str, args: Value) -> Result<String, String> {
    call_tool(l, tool, &args, &Arc::new(AtomicBool::new(false)))
}

fn ok(l: &Local, tool: &str, args: Value) -> String {
    call(l, tool, args.clone()).unwrap_or_else(|e| panic!("{tool} {args}: {e}"))
}

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs()).max(1e-300)
}

const MU0: f64 = 4.0e-7 * std::f64::consts::PI;

#[test]
fn region_tools_write_read_and_clear_with_clear_errors() {
    let l = Local::new();
    ok(&l, "new_model", json!({"name": "regions"}));
    ok(&l, "add_component", json!({"kind": "mag_domain_2d", "name": "Dom"}));
    ok(&l, "add_component", json!({"kind": "body", "name": "B"}));
    assert!(ok(&l, "get_mag_regions", json!({"component": "Dom"})).ends_with("mag_regions: (none)"));

    // an array; the material of a region that names none is air
    let r = ok(
        &l,
        "set_mag_regions",
        json!({"component": "Dom", "regions": [{"name": "core", "material": "M19"}, {"name": "gap"}]}),
    );
    assert_eq!(r, "set mag_regions on Dom (2 region(s): core (M19), gap (Air))");
    let g = ok(&l, "get_mag_regions", json!({"component": "Dom"}));
    let body = g.split_once("mag_regions:\n").unwrap().1;
    let stored: Vec<Value> = serde_json::from_str(body).unwrap();
    assert_eq!(stored.len(), 2);
    assert_eq!((stored[0]["name"].as_str(), stored[0]["material"].as_str()), (Some("core"), Some("M19")));
    assert_eq!(stored[1]["material"], "Air");

    // the object form with a source current density, and the JSON string form
    ok(
        &l,
        "set_mag_regions",
        json!({"component": "Dom", "regions": {"regions": [{"name": "coil", "material": "Copper", "j_src": 1.0e6}]}}),
    );
    let g = ok(&l, "get_mag_regions", json!({"component": "Dom"}));
    let stored: Vec<Value> = serde_json::from_str(g.split_once("mag_regions:\n").unwrap().1).unwrap();
    assert_eq!(stored.len(), 1);
    assert_eq!(stored[0]["j_src"].as_f64(), Some(1.0e6));
    let r =
        ok(&l, "set_mag_regions", json!({"component": "Dom", "regions": r#"[{"name": "s", "material": "Copper"}]"#}));
    assert!(r.contains("1 region(s): s (Copper)"), "{r}");

    // an empty string clears
    assert_eq!(ok(&l, "set_mag_regions", json!({"component": "Dom", "regions": ""})), "cleared mag_regions on Dom");
    assert!(ok(&l, "get_mag_regions", json!({"component": "Dom"})).ends_with("mag_regions: (none)"));

    // errors name the rule
    let e = call(&l, "set_mag_regions", json!({"component": "B", "regions": [{"name": "x"}]})).unwrap_err();
    assert!(
        e.contains("B [body] does not support mag_regions")
            && e.contains("mag_domain_2d")
            && e.contains("mag_domain_3d"),
        "{e}"
    );
    let e = call(&l, "get_mag_regions", json!({"component": "B"})).unwrap_err();
    assert!(e.contains("B [body] has no mag_regions"), "{e}");
    let e = call(&l, "get_mag_regions", json!({"component": "Zed"})).unwrap_err();
    assert!(e.contains("no component 'Zed'") && e.contains("Dom"), "{e}");
    let e = call(&l, "set_mag_regions", json!({"component": "Dom", "regions": "{not json"})).unwrap_err();
    assert!(e.contains("invalid mag_regions JSON"), "{e}");
    let e = call(&l, "set_mag_regions", json!({"component": "Dom", "regions": [{"material": "Air"}]})).unwrap_err();
    assert!(e.contains("invalid mag_regions entry") && e.contains("name"), "{e}");
    let e = call(&l, "set_mag_regions", json!({"component": "Dom", "regions": 42})).unwrap_err();
    assert!(e.contains("'regions' must be a JSON array"), "{e}");
}

/// `set_mag_regions` accepts `regions: null` to clear the inline regions as documented, while still requiring the
/// `regions` argument key to be present.
#[test]
fn null_clears_the_regions_as_documented() {
    let l = Local::new();
    ok(&l, "add_component", json!({"kind": "mag_domain_2d", "name": "Dom"}));
    ok(&l, "set_mag_regions", json!({"component": "Dom", "regions": [{"name": "core", "material": "M19"}]}));
    let r = call(&l, "set_mag_regions", json!({"component": "Dom", "regions": null}));
    assert_eq!(r.as_deref(), Ok("cleared mag_regions on Dom"), "{r:?}");
    assert!(ok(&l, "get_mag_regions", json!({"component": "Dom"})).ends_with("mag_regions: (none)"));
    let e = call(&l, "set_mag_regions", json!({"component": "Dom"})).unwrap_err();
    assert!(e.contains("missing required argument 'regions'"), "{e}");
}

#[test]
fn field_summary_of_the_saturable_c_core_closes_amperes_law() {
    let l = Local::new();
    ok(&l, "load_example", json!({"name": "mag_c_core_reluctance"}));
    let e = call(&l, "get_mag_field_summary", json!({})).unwrap_err();
    assert!(e.contains("no results yet") && e.contains("run_study"), "{e}");
    ok(&l, "run_study", json!({"max_channels": 1}));
    let e = call(&l, "get_mag_field_summary", json!({"case": 5})).unwrap_err();
    assert!(e.contains("no results for case 5") && e.contains("cases with results: 0"), "{e}");

    let s: Value = serde_json::from_str(&ok(&l, "get_mag_field_summary", json!({}))).unwrap();
    assert_eq!((s["case"].as_u64(), s["demagnetized"].as_bool()), (Some(0), Some(false)));
    let dom = &s["domains"][0];
    assert_eq!(dom["kind"], "0D reluctance network");
    let branch = |comp: &str| {
        dom["branches"]
            .as_array()
            .unwrap()
            .iter()
            .find(|b| b["comp"] == comp)
            .unwrap_or_else(|| panic!("no branch {comp}: {dom}"))
    };
    let (core, gap, winding) = (branch("Core"), branch("AirGap"), branch("Winding"));
    let f = |b: &Value, k: &str| b[k].as_f64().unwrap();

    // one series loop: the same flux in every branch
    let phi = f(winding, "flux_wb");
    assert!(close(f(core, "flux_wb"), phi, 1e-9) && close(f(gap, "flux_wb"), phi, 1e-9));
    // Ampere's law: H_core l_core + H_gap g = N I = 200 turns x 12 A
    let mmf = f(core, "h_am") * 0.24 + f(gap, "h_am") * 1e-3;
    assert!(close(mmf, 200.0 * 12.0, 1e-4), "sum H l = {mmf} A vs 2400 A");
    // the gap: B = Phi / A_g, H = B / mu0, W = Phi^2 g / (2 mu0 A_g), F = W / g
    let (a_g, g) = (4e-4, 1e-3);
    assert!(close(f(gap, "b_t"), phi / a_g, 1e-3), "gap B {} vs Phi/A {}", f(gap, "b_t"), phi / a_g);
    assert!(
        close(f(gap, "h_am"), f(gap, "b_t") / MU0, 1e-4),
        "gap H {} vs B/mu0 {}",
        f(gap, "h_am"),
        f(gap, "b_t") / MU0
    );
    let w_gap = phi * phi * g / (2.0 * MU0 * a_g);
    assert!(close(f(gap, "energy_j"), w_gap, 1e-3), "gap energy {} vs {w_gap}", f(gap, "energy_j"));
    assert!(close(f(gap, "force_n").abs(), w_gap / g, 1e-3), "gap force {} vs {}", f(gap, "force_n"), w_gap / g);
    // the core is saturated: flux density above 1.5 T (M19 steel), and below the unsaturated linear estimate
    assert!(f(core, "b_t") > 1.5 && f(core, "b_t") < 2.1, "{}", f(core, "b_t"));
    // The magnetic circuit solved here independently: M19 class curve B(H) = mu0 H + J(H), J = J1 x / (1 + x^q)^(1/q) +
    // J2 H / (H + a2), x = H / a1, (J1, a1, q, J2, a2) = (1.40 T, 180 A/m, 3.2, 0.70 T, 5000 A/m), the stacking factor
    // 0.95 between the core and the gap flux density (B_g = 0.95 B_c, equal areas), and H_c l_c + B_g g / mu0 = N I.
    // The preset stores the curve as a table, so the interpolation of the table is the difference: observed -3.4e-5
    // relative in B and +4.1e-5 in H, so 1e-4 is about twice that.
    let b_of_h = |h: f64| {
        let x = h / 180.0;
        MU0 * h + 1.40 * x / (1.0 + x.powf(3.2)).powf(1.0 / 3.2) + 0.70 * h / (h + 5000.0)
    };
    let mmf_of_h = |h: f64| h * 0.24 + 0.95 * b_of_h(h) / MU0 * 1e-3;
    let (mut lo, mut hi) = (1.0_f64, 1.0e6_f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mmf_of_h(mid) < 2400.0 { lo = mid } else { hi = mid }
    }
    let b_core_ref = b_of_h(0.5 * (lo + hi));
    crate::common::measure("c_core_b_core", f(core, "b_t"), b_core_ref);
    crate::common::measure("c_core_h_core", f(core, "h_am"), 0.5 * (lo + hi));
    assert!(
        close(f(core, "h_am"), 0.5 * (lo + hi), 1e-4),
        "core field strength {} A/m vs the solution of the magnetic circuit {} A/m",
        f(core, "h_am"),
        0.5 * (lo + hi)
    );
    assert!(
        close(f(core, "b_t"), b_core_ref, 1e-4),
        "core flux density {} T vs the solution of the magnetic circuit {b_core_ref} T",
        f(core, "b_t")
    );
    // the copper loss is I^2 R = 12^2 x 2 Ohm = 288 W; energies add up to the totals of the summary
    assert!(close(s["total_copper_loss_w"].as_f64().unwrap(), 288.0, 1e-4), "{}", s["total_copper_loss_w"]);
    assert!(s["peak_b_t"].as_f64().unwrap() >= f(core, "b_t") - 1e-9);
    let stored: f64 = dom["branches"].as_array().unwrap().iter().map(|b| f(b, "energy_j")).sum();
    assert!(
        close(stored, s["total_stored_energy_j"].as_f64().unwrap(), 1e-9),
        "branch energies {stored} vs total {}",
        s["total_stored_energy_j"]
    );

    // a domain filter that matches the network keeps it; one that matches nothing leaves no domain and zero totals
    let some: Value = serde_json::from_str(&ok(&l, "get_mag_field_summary", json!({"domain": "reluctance"}))).unwrap();
    assert_eq!(some["domains"].as_array().unwrap().len(), 1);
    let none: Value =
        serde_json::from_str(&ok(&l, "get_mag_field_summary", json!({"domain": "no_such_domain"}))).unwrap();
    assert!(none["domains"].as_array().unwrap().is_empty());
    assert_eq!(none["peak_b_t"].as_f64(), Some(0.0));

    // a model without magnetics says so
    let plain = Local::new();
    ok(&plain, "load_example", json!({"name": "el_rc_step"}));
    ok(&plain, "run_study", json!({"max_channels": 1}));
    let e = call(&plain, "get_mag_field_summary", json!({})).unwrap_err();
    assert!(e.contains("no magnetics results"), "{e}");
}
