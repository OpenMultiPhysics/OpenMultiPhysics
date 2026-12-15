#![allow(unused_imports)]
use super::*;
use omp_core::model::{Case, ChoiceCaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// A moving block is stopped by a bushing: plastic translational bushing versus the elastic 6-DOF mate bushing (cases).
pub fn build() -> Project {
    let mut b = B::new(
        "Bushing stopping a block - plastic and mate types (cases)",
        "A 10 kg block flies along x at 2 m/s (no gravity) into a bushing between the block and the ground, whose translational stiffness is 1e5 N/m and which is run as two cases of the choice parameter [type]. 'Plastic (translations)': the force is elastic up to the yield force of 200 N (at x_y = 0.002 m) and constant beyond, so the block's 20 J are absorbed by the elastic energy 0.2 J and the plastic work 200 N (x - x_y): x_max = x_y + (E - 0.2 J) / 200 N = 0.101 m (run: 0.1010 m), and the block comes to rest on the elastic branch with a permanent set x_max - x_y = 0.099 m around which it rings (run, mean of the last 0.2 s: 0.0991 m). 'Mate (6 DOF, ChLinkMate-style)': an elastic six-degree-of-freedom bushing with no yield, so the block oscillates undamped with amplitude v sqrt(m / k) = 0.020 m and period 2 pi sqrt(m / k) = 62.8 ms (run: +0.01999 / -0.02000 m). HHT time integration, dt = 0.5 ms.",
    );
    let block = b.add(
        "body",
        "Block",
        300.0,
        120.0,
        &[
            ("mass_mode", ch("Given mass and inertia")),
            ("mass", n(10.0)),
            ("inertia", v3(0.1, 0.1, 0.1)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("vel", v3(2.0, 0.0, 0.0)),
        ],
    );
    b.set_geom(block, box_asset("Block", [0.0; 3], [0.2, 0.2, 0.2], [0.0; 3]));
    let crush = b.add(
        "bushing",
        "Crush",
        560.0,
        120.0,
        &[
            ("type", Value::Param("type".into())),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("axis", v3(0.0, 0.0, 1.0)),
            ("kt", v3(1e5, 1e5, 1e5)),
            ("ct", v3(0.0, 0.0, 0.0)),
            ("kr", v3(1e3, 1e3, 1e3)),
            ("cr", v3(1.0, 1.0, 1.0)),
            ("yield", v3(200.0, 200.0, 200.0)),
        ],
    );
    b.con(crush, "A", block, "frame");
    b.p.cases.cases = vec![Case { name: "Plastic".into(), active: true }, Case { name: "Mate".into(), active: true }];
    b.p.cases.choice_params = vec![ChoiceCaseParam {
        name: "type".into(),
        description: "bushing type".into(),
        options: vec!["Generic (6 DOF)".into(), "Spherical (translations only)".into(), "Plastic (translations)".into(), "Mate (6 DOF, ChLinkMate-style)".into()],
        values: vec!["Plastic (translations)".into(), "Mate (6 DOF, ChLinkMate-style)".into()],
    }];
    let s = &mut b.p.study;
    s.t_end = 0.6;
    s.dt = 5e-4;
    s.out_dt = 2e-3;
    s.integrator = Integrator::Hht;
    s.gravity = [0.0, 0.0, 0.0];
    b.p
}
