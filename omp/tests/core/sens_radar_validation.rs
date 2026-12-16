//! Model check of the radar sensor (`sens_radar`, Chrono::Sensor ChRadarSensor): without a ray tracing backend
//! (`omp::chrono::sensor_available() < 2`) the check reports the missing render backend as an error; a build with one
//! reports none. Fields of view and range outside their physical limits are errors in every build: horizontal field of view
//! in (0, 360] deg, vertical in (0, 180) deg, maximum distance > 0, at least one beam in each direction. Structural check
//! of `omp::validate::validate`, no numerical reference.

use crate::common::*;
use omp::validate::validate;

fn radar(params: &[(&str, Value)]) -> Project {
    let mut b = B::new("radar", "");
    let car = b.add("body", "Car", 0.0, 0.0, &[]);
    let r = b.add("sens_radar", "Radar", 200.0, 0.0, params);
    b.con(r, "body", car, "frame");
    b.p.study.kind = StudyKind::Transient;
    b.p
}

fn errors(p: &Project) -> Vec<String> {
    validate(p).into_iter().filter(|i| i.error).map(|i| i.msg).collect()
}

#[test]
fn radar_reports_the_missing_render_backend() {
    let errs = errors(&radar(&[]));
    let has_backend_error = errs.iter().any(|m| m.contains("need a Chrono::Sensor ray tracing backend"));
    let has_unavailable = errs.iter().any(|m| m.contains("built without Chrono::Sensor"));
    match omp::chrono::sensor_available() {
        2 => assert!(
            !has_backend_error && !has_unavailable,
            "a build with a render backend must accept a radar: {errs:#?}"
        ),
        1 => assert!(has_backend_error, "no render backend: expected the backend error, got {errs:#?}"),
        _ => assert!(has_unavailable, "no Chrono::Sensor: expected the unavailable error, got {errs:#?}"),
    }
}

#[test]
fn radar_rejects_invalid_geometry() {
    for (params, needle) in [
        (vec![("hfov", n(0.0))], "horizontal field of view must be between 0 and 360 deg"),
        (vec![("hfov", n(400.0))], "horizontal field of view must be between 0 and 360 deg"),
        (vec![("vfov", n(0.0))], "vertical field of view must be between 0 and 180 deg"),
        (vec![("vfov", n(180.0))], "vertical field of view must be between 0 and 180 deg"),
        (vec![("max_dist", n(-5.0))], "maximum distance must be > 0"),
        (vec![("h_samples", i(0))], "at least 1 horizontal and 1 vertical beam"),
        (vec![("rate", n(0.0))], "sample rate must be > 0"),
    ] {
        let errs = errors(&radar(&params));
        assert!(
            errs.iter().any(|m| m.contains(needle)),
            "{params:?}: expected an error containing '{needle}', got {errs:#?}"
        );
    }
    // the default radar has no geometry error
    assert!(
        !errors(&radar(&[])).iter().any(|m| m.contains("field of view") || m.contains("maximum distance")),
        "default radar"
    );
}
