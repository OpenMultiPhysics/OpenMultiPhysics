//! Report templates: pointers to KPIs, channels, metrics, scalars and plots render into Markdown, HTML and PNG / SVG
//! plots; a second render of a changed result refreshes every number.

use omp::opt::kpi::eval_measurement;
use omp::report::*;
use omp::studies::drive_cycle::*;
use omp::studies::effmap::*;

fn result_for(mass: f64) -> (omp::run::CaseResult, DriveCycleResult) {
    let drive = MotorDrive::new(
        PmsmSpec::linear(4.0, 0.015, 0.2e-3, 0.6e-3, 0.095),
        DriveLimits { vdc: 400.0, k_u: 0.95, svpwm: true, i_max: 400.0 },
    );
    let map = compute_map(&drive, &EffMapSettings { speed_max_rpm: 9000.0, n_speed: 13, n_torque: 11 }).unwrap();
    let cycle =
        DriveCycle::from_speed_kmh("ramp", 1.0, &[0.0, 10.0, 20.0, 30.0, 40.0, 40.0, 30.0, 20.0, 10.0, 0.0, 0.0]);
    let mut car = VehicleSpec::default();
    car.mass_kg = mass;
    let r = simulate_drive_cycle(&cycle, &car, &map).unwrap();
    (r.to_case_result(), r)
}

const TEMPLATE: &str = "# Cycle report: {{info: case}}\n\n\
{{# this comment is removed}}\n\
Distance {{value: distance_km | fmt=.3f unit=km}}, peak speed {{kpi: max(\"Vehicle.speed\") | fmt=.1f}}, final speed {{channel: Vehicle.speed | stat=final fmt=.1f}}.\n\n\
Battery energy {{metric: Cycle.battery_wh | fmt=.2f}} Wh. Escaped: \\{{not a pointer}}.\n\n\
{{check: max(\"Vehicle.speed\") < 100 | label=\"Speed below limit\"}}\n\n\
{{check: max(\"Vehicle.speed\") > 100 | label=\"Impossible gate\"}}\n\n\
{{plot: Vehicle.speed; Motor.speed | title=Speeds}}\n\n\
{{table: Vehicle.speed; Battery.power | times=0,2,4}}\n\n\
{{channels}}\n\n\
{{kpi: nosuch(\"x\")}}\n";

#[test]
fn report_template_renders_and_refreshes() {
    let (res, dc) = result_for(1650.0);
    let mut ctx = ReportContext::default();
    ctx.result = Some(&res);
    ctx.scalars = dc.scalars();
    let rep = render_report(TEMPLATE, &ctx).expect("render");
    let md = &rep.markdown;
    assert!(md.starts_with("# Cycle report: ramp"), "{md}");
    assert!(!md.contains("this comment"));
    assert!(md.contains(&format!("Distance {:.3} km", dc.total_distance_km)), "{md}");
    let peak = eval_measurement("max(\"Vehicle.speed\")", &res, &[], "").unwrap();
    assert!(md.contains(&format!("peak speed {:.1}", peak)), "{md}");
    assert!(md.contains(&format!("Battery energy {:.2} Wh", dc.battery_wh)), "{md}");
    assert!(md.contains("Escaped: {{not a pointer}}."), "{md}");
    assert!(md.contains("**PASS** Speed below limit") && md.contains("**FAIL** Impossible gate"), "{md}");
    assert_eq!(rep.checks.len(), 2);
    assert!(!rep.all_checks_passed());
    assert!(md.contains("![Speeds](plot_1.png)"));
    assert!(md.contains("| time [s] |") && md.contains("| Channel | Unit | Min | Max | Final |"));
    assert!(md.contains("**[unresolved:") && rep.warnings.len() == 1, "{:?}", rep.warnings);
    // plots
    assert_eq!(rep.plots.len(), 1);
    assert!(rep.plots[0].png.starts_with(&[0x89, b'P', b'N', b'G']));
    assert!(rep.plots[0].svg.contains("<svg") && rep.plots[0].svg.contains("polyline"));
    // HTML with the inline SVG, table and heading
    assert!(
        rep.html.contains("<h1>Cycle report: ramp</h1>") && rep.html.contains("<table>") && rep.html.contains("<svg")
    );
    // strict mode turns the unresolved pointer into an error
    assert!(render_report_opts(TEMPLATE, &ctx, true).is_err());

    // refresh: a heavier vehicle changes the numbers of the same template
    let (res2, dc2) = result_for(2200.0);
    let mut ctx2 = ReportContext::default();
    ctx2.result = Some(&res2);
    ctx2.scalars = dc2.scalars();
    let rep2 = render_report(TEMPLATE, &ctx2).unwrap();
    assert!(dc2.battery_wh > dc.battery_wh);
    assert!(rep2.markdown.contains(&format!("Battery energy {:.2} Wh", dc2.battery_wh)));
    assert_ne!(rep.markdown, rep2.markdown);

    // files
    let dir = std::env::temp_dir().join(format!("omp_report_test_{}", std::process::id()));
    let files = rep.write_to_dir(&dir, "report").unwrap();
    assert!(files.iter().any(|p| p.ends_with("report.md")) && files.iter().any(|p| p.ends_with("plot_1.png")));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn number_formats() {
    assert_eq!(format_value(3.14159, ".2f"), "3.14");
    assert_eq!(format_value(1234.5678, ".4g"), "1235");
    assert_eq!(format_value(0.5, ".4g"), "0.5");
    assert_eq!(format_value(12345678.0, ".4g"), "1.235e7");
    assert_eq!(format_value(2.5, "d"), "3");
    assert_eq!(format_value(f64::NAN, ".3f"), "NaN");
}
