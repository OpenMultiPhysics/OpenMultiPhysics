//! Model checks of the hydrodynamic body and the sensors: a missing data file, an unwired body and an unavailable Chrono
//! module give clear errors (the Chrono build option is named). The checks that depend on the Chrono build adapt to it.

use crate::common::*;

fn errors(p: &Project) -> Vec<String> {
    omp::validate::validate(p).into_iter().filter(|i| i.error).map(|i| i.msg).collect()
}

#[test]
fn hydro_body_checks() {
    let mut p = demo_id("hydro_sphere_regular_waves");
    let e = errors(&p);
    let na = e.iter().any(|m| m.contains("CH_ENABLE_MODULE_FSI_TDPF=ON"));
    assert_eq!(
        na,
        !omp::chrono::tdpf_available(),
        "the unavailable-module error must appear exactly without Chrono::FSI-TDPF: {e:?}"
    );
    // the data file of the example exists in the Chrono data folder
    assert!(!e.iter().any(|m| m.contains("does not exist")), "{e:?}");
    // a missing data file
    p.components
        .iter_mut()
        .find(|c| c.kind == "hydro_body")
        .unwrap()
        .params
        .insert("h5".into(), Value::Text("no/such/file.h5".into()));
    assert!(errors(&p).iter().any(|m| m.contains("does not exist")));
    // an unwired body
    let mut q = demo_id("hydro_sphere_regular_waves");
    q.connections.retain(|c| c.a.interface != "body" && c.b.interface != "body");
    assert!(errors(&q).iter().any(|m| m.contains("wire 'body'")));
}

#[test]
fn sensor_checks() {
    let mut p = demo_id("sens_imu_gps_spring_mass");
    let e = errors(&p);
    let na = e.iter().any(|m| m.contains("CH_ENABLE_MODULE_SENSOR=ON"));
    assert_eq!(na, omp::chrono::sensor_available() == 0, "{e:?}");
    p.connections.retain(|c| c.a.interface != "body" && c.b.interface != "body");
    assert!(errors(&p).iter().any(|m| m.contains("wire 'body'")));
    // a negative noise level
    let mut q = demo_id("sens_imu_gps_spring_mass");
    q.components.iter_mut().find(|c| c.kind == "sens_imu").unwrap().params.insert("acc_noise".into(), Value::Num(-1.0));
    assert!(errors(&q).iter().any(|m| m.contains("must be >= 0")));
}
