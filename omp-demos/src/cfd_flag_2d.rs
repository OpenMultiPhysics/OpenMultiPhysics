#![allow(unused_imports)]
use super::*;
use omp_core::geom::{GeomEntityKind, GeomInterfaceDef, GeomSelector};
use omp_core::library::Domain;
use omp_core::model::{Case, CaseParam, FnSpec, Integrator, Project, StudyKind, Value};

/// Flexible flag (FE beam) behind a fixed cylinder in a 2D lattice Boltzmann channel flow: detailed fluid–structure coupling.
pub fn build() -> Project {
    let mut b = B::new(
        "Flexible flag behind a cylinder (2D CFD + FE beam, detailed FSI)",
        "Turek–Hron style fluid–structure benchmark at a modest Reynolds number: air at U∞ = 0.15 m/s flows through a 0.4 × 0.16 m channel (no-slip walls above and below, free stream in and out; `omp-lbm` D2Q9, 640 × 256 cells of 0.625 mm) past a fixed cylinder of D = 10 mm (Re = U∞·D/ν ≈ 100, 16 cells across, simplified voxelized coupling). A light, soft flag of 40 mm length (4 D) and 0.5 mm thickness (Euler beam elements in the x–y plane, E = 50 kPa, ρ = 300 kg/m³, mass ratio ≈ 3, first bending mode ≈ 0.6 Hz in vacuum) is clamped to the rear of the cylinder (fixed support at end A) and wired through its 'all nodes' interface to a second CFD body with the detailed coupling: immersed boundary markers 0.7 cells apart along the beam section follow the deformed flag, the fluid gets a direct-forcing force at every marker and the element-wise fluid load acts on the beam nodes. At this Reynolds number the flag, 4 D long, acts as a splitter plate: it suppresses the Kármán street of the bare cylinder (f ≈ 2.5 Hz), the wake stays nearly symmetric and the flag only quivers (tip deflection ≈ 0.1 mm; the cylinder's mean C_d drops to ≈ 1.4 from 1.45 without the flag); the tip deflection, the loads on the flag and the lift on the cylinder are in the plots. A longer run, a lighter or softer flag or a higher speed starts the flapping. Inflow and outflow are both far-field faces at the free stream (a uniform plug between the no-slip walls), so the outlet is slightly over-constrained. The load is per unit depth times the domain's z size (1 m), which is also the depth of the beam section (Width Z = 1 m, Width Y = the thickness). Cases: the flag at ρ = 300 kg/m³ with the staggered coupling ('Coupling iterations' 1, load relaxation 1: the run log's added-mass estimate is m_a = ρ_f·π·(L/2)² ≈ 1.5 g per metre of span against 6 g of flag, and the lattice's impulse within one exchange of 2.5 ms (6 LBM steps: forcing band, pressure wave and viscous layer) only ≈ 0.26 g, so ω·(1 + k₀/m_s) ≈ 1.03 < 2 holds), and a 200 times lighter membrane (ρ = 1.5 kg/m³, 0.03 g per metre: m_a ≈ 50 × its mass and the one-exchange impulse ≈ 9 × it) with the strong coupling (up to 8 sub-iterations per step; 'coupling iterations' of the domain shows what it takes, about 2–3 per step). With 'Coupling iterations' 1 the membrane case diverges within 0.05 s (the model check warns: the staggered scheme is unstable there); the strong coupling holds it, and it quivers like the heavy flag. The domain's 'Fluid–structure coupling' attribute switches all objects between the detailed and the simplified coupling (the flag is then voxelized as a rigid prism two cells wide that follows the best-fit rigid motion of its nodes): use it, or a case parameter, to compare both. The shedding is started by the flag and cylinder sitting 0.5 mm off the center line. Keep the free stream along +x at the speed the lattice is sized for (the reference speed follows the largest |U∞|, and the lattice relaxation time shrinks toward 1/2 with it): a free stream that reverses (a sine with zero mean) presses on the free tip of the flag, which then buckles like a column in compression and folds back through the cylinder (the FE flag has no contact with the CFD cylinder); a stream with a y component runs into the no-slip walls. The run then stops with a 'lattice diverged' error.",
    );
    let dom = b.add(
        "cfd_domain",
        "Channel",
        560.0,
        300.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("cells", i(640)),
            ("u_inf", f(FnSpec::Const { v: 0.15 })),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("bc_y", ch("No-slip walls")),
            ("fsi", ch(omp_core::cfd::defs::FSI_MODES[0])),
            ("frame_px", i(320)),
            ("fsi_iter", Value::Param("iters".into())),
        ],
    );
    b.set_geom(dom, rect_asset("Channel", [0.0, 0.0], [0.4, 0.16], 0.0));
    let cyl = b.add("cfd_body", "Cylinder", 120.0, 100.0, &[("source", ch("Geometry asset")), ("coupling", ch(omp_core::cfd::defs::COUPLINGS[0]))]);
    b.set_geom(cyl, circle_asset("Cylinder", [-0.1, 0.0005], 0.005));
    let flag = b.add(
        "fe_line",
        "Flag",
        160.0,
        300.0,
        &[
            ("element", ch("Euler beam")),
            ("section", ch("Rectangular")),
            ("wy", n(0.0005)),
            ("wz", n(1.0)),
            ("ydir", v3(0.0, 1.0, 0.0)),
            ("E", n(5.0e4)),
            ("nu", n(0.3)),
            ("rho", Value::Param("rho_flag".into())),
            ("beta", n(1e-4)),
        ],
    );
    b.set_geom(
        flag,
        line_asset(
            vec![[-0.095, 0.0005, 0.0], [-0.055, 0.0005, 0.0]],
            vec![GeomInterfaceDef {
                name: "all nodes".into(),
                entity_kind: GeomEntityKind::Point,
                selectors: vec![GeomSelector::All],
                surface_only: true,
                frame_axis: None,
                default_domain: Some(Domain::Mech),
            }],
            0.002,
        ),
    );
    b.fix(flag, "end A", 40.0, 300.0);
    let fsi = b.add("cfd_body", "Flag flow", 360.0, 200.0, &[("coupling", ch(omp_core::cfd::defs::COUPLINGS[1])), ("spacing", n(0.7)), ("relax", n(1.0)), ("a_ref", n(0.04))]);
    let probe = b.add("cfd_probe", "Wake probe", 560.0, 100.0, &[("pos", v3(-0.02, 0.004, 0.0))]);
    b.con(cyl, "domain", dom, "objects");
    b.con(fsi, "body", flag, "all nodes");
    b.con(fsi, "domain", dom, "objects");
    b.con(probe, "domain", dom, "objects");
    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.t_end = 8.0;
    s.dt = 2.5e-3;
    s.out_dt = 0.02;
    s.integrator = Integrator::Hht;
    s.solver_qr = false;
    b.p.cases.cases = vec![Case { name: "ρ = 300 kg/m³, staggered".into(), active: true }, Case { name: "ρ = 1.5 kg/m³, strong coupling".into(), active: true }];
    b.p.cases.params = vec![
        CaseParam { name: "rho_flag".into(), unit: "kg/m³".into(), description: "density of the flag".into(), values: vec![300.0, 1.5] },
        CaseParam { name: "iters".into(), unit: "-".into(), description: "coupling iterations of the domain (1: staggered)".into(), values: vec![1.0, 8.0] },
    ];
    b.p
}
