#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// The rolling-bearing rotor run with four bearing types as cases: deep groove ball, angular contact ball, cylindrical roller and tapered roller.
pub fn build() -> Project {
    let mut p = super::bearing_ball_rotor::build();
    p.name = "Rotor in rolling bearings - ball, angular contact, cylindrical and tapered roller (cases)".into();
    p.description = "The 200 kg rigid rotor of the deep groove example (1500 rpm, two bearings 0.3 m apart, Z = 9 elements of 12.7 mm on a 65 mm pitch circle, zero clearance, F_r = m g / 2 = 981 N per bearing) is run with four bearing types, selected by the case choice parameter [type]: 'Deep groove ball', 'Angular contact ball' (nominal contact angle 20 deg), 'Cylindrical roller' (12 mm effective length, line contact Q = K delta^(10/9) from Palmgren's formula) and 'Tapered roller' (20 deg). Bearing B is mounted reversed (axis -x), so the two angled bearings oppose each other and carry each other's axial load. Check: with the element positions psi_j = psi0 + 2 pi j / Z on the loaded side (|psi_j| < 90 deg), a contact law Q = K (delta cos psi cos alpha)^n gives the largest element load Q_max = F_r max(cos^n psi_j) / (cos alpha sum cos^(n+1) psi_j), with n = 3/2 for balls and 10/9 for rollers. The cage carries the elements around, so Q_max pulses between psi0 = 0 (an element on the load line) and psi0 = 180 deg / Z (half a pitch later): 478.0 / 432.6 N (deep groove), 508.7 / 460.4 N (angular contact), 448.1 / 413.0 N (cylindrical roller) and 476.9 / 439.5 N (tapered roller). Run, largest and smallest value after 0.12 s: 478.5 / 432.0, 508.2 / 458.6, 447.8 / 412.8 and 476.5 / 439.4 N, with a mean radial force of 981.0 N in every case. The angled bearings also develop an axial force (mean 426 N angular contact, 449 N tapered roller); the deep groove and the cylindrical roller bearing carry none. Reference for the contact laws: Harris, Rolling Bearing Analysis, and Hamrock and Dowson, Ball Bearing Lubrication.".into();
    p.components.retain(|c| c.kind != "ctl_life_bearing");
    for c in p.components.iter_mut().filter(|c| c.kind == "bearing_rolling") {
        c.params.insert("type".into(), Value::Param("type".into()));
        c.params.insert("alpha0".into(), n(20.0));
        c.params.insert("length".into(), n(0.012));
        if c.name == "BearingB" {
            c.params.insert("axis".into(), v3(-1.0, 0.0, 0.0));
        }
    }
    p.cases.cases = vec![
        Case { name: "Deep groove".into(), active: true },
        Case { name: "Angular contact".into(), active: true },
        Case { name: "Cylindrical roller".into(), active: true },
        Case { name: "Tapered roller".into(), active: true },
    ];
    p.cases.choice_params = vec![ChoiceCaseParam {
        name: "type".into(),
        description: "rolling bearing type".into(),
        options: vec!["Deep groove ball".into(), "Angular contact ball".into(), "Cylindrical roller".into(), "Tapered roller".into()],
        values: vec!["Deep groove ball".into(), "Angular contact ball".into(), "Cylindrical roller".into(), "Tapered roller".into()],
    }];
    p
}
