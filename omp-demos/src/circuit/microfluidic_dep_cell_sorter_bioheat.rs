//! 3D microfluidic dielectrophoresis (DEP) Y-channel cell sorter (`omp-lbm` DEP Lagrangian
//! particle separation: live pDEP vs. dead nDEP cells) paired with `Tetra 4_P` electrostatics
//! and RF/Joule perfused biological tissue Pennes bioheat.
use crate::prelude::*;
use omp_core::biomed::bioheat::{BioheatMaterial, steady_planar_analytical};
use omp_core::biomed::dep::{DepMedium, DepParticle, EPS0, crossover_frequencies_hz};
use omp_core::materials::{MaterialAppearance, find_builtin_material};
use std::f64::consts::PI;

fn vol_region(name: &str, min: [f64; 3], max: [f64; 3]) -> GeomInterfaceDef {
    GeomInterfaceDef {
        name: name.into(),
        entity_kind: GeomEntityKind::Volume,
        selectors: vec![GeomSelector::Box { min, max }],
        surface_only: false,
        frame_axis: None,
        default_domain: None,
    }
}

pub fn build() -> Project {
    let cell = DepParticle::SingleShell {
        radius_m: 6.2e-6,
        membrane_thickness_m: 7.0e-9,
        cyt_rel_perm: 60.0,
        cyt_sigma_s_m: 0.62,
        mem_rel_perm: 8.5,
        mem_sigma_s_m: 1.0e-6,
        density_kg_m3: 1050.0,
    };
    let med = DepMedium { sigma_s_m: 0.055, ..Default::default() };
    let f_xo = crossover_frequencies_hz(&cell, &med, 100.0, 5.0e8);
    let mat_bio = BioheatMaterial::default();
    let t_center_k = steady_planar_analytical(0.2e-3, 0.4e-3, &mat_bio, 2.5e7, 310.15, 310.15);

    // Analytic Pohl DEP Stokes drift velocity: v_DEP = r^2 * eps_0 * eps_r_m * Re[f_CM] * grad(|E|^2) / (3 * mu)
    let r_cell = 6.2e-6;
    let mu_buf = 1.0e-3;
    let eps_m = 78.5 * EPS0;
    let grad_e2 = 3.0e14;
    let cm_live = 0.75;
    let cm_dead = -0.45;
    let v_dep_live = r_cell * r_cell * eps_m * cm_live * grad_e2 / (3.0 * mu_buf);
    let v_dep_dead = r_cell * r_cell * eps_m * cm_dead * grad_e2 / (3.0 * mu_buf);
    let _ = PI;

    let desc = format!(
        "Coupled 3D microfluidic dielectrophoresis (DEP) Y-channel cell sorter linking 3D Tetra 4_P \
         electrostatics, 3D omp-lbm Lagrangian DEP particle sorting, and 3D thermal bioheat \
         (Transient study, 0.08 s). \
         Top lane (3D CFD DEP sorting, omp-lbm D3Q19): aqueous buffer flows at U = 15 mm/s (Re = 3.0) \
         through a 1.2 x 0.4 x 0.2 mm microfluidic Y-channel (36 x 12 x 6 FP32 cells, dx = 33.3 um, \
         tau = 0.59) with a downstream outlet splitter septum. Two Lagrangian cell populations \
         (d = 12.4 um, r = 6.2 um, rho = 1050 kg/m^3, 60 cells each) wire their `electro` interfaces \
         directly to DepChannel to sample the live 3D FE gradient grad(|E|^2) and apply Pohl DEP \
         force F_DEP = 2*pi*r^3*eps_m*Re[f_CM]*grad(|E|^2): viable cells (positive DEP, Re[f_CM] = +{cml:.2}) \
         migrate toward the high-field upper (+y) drive electrode into the collection branch, while \
         lysed/dead cells (negative DEP, Re[f_CM] = {cmd:.2}) repel into the lower (-y) waste outlet \
         (analytic reference at grad(|E|^2) = 3.0e14 V^2/m^3: v_DEP = +{vl:.2} / {vd:.2} mm/s). \
         Middle lane (3D FE electrostatics): co-located 1.2 x 0.4 x 0.2 mm conducting buffer channel \
         (Tetra 4_P, eps_r = 78.5, sigma = 0.055 S/m, alpha_T = 0.015 /K) with a focused 25 V upper \
         electrode strip opposing a broad lower ground electrode (generating non-uniform grad(|E|^2) \
         along +y; mammalian single-shell first crossover f_xo1 = {fxo:.1} kHz). \
         Bottom lane (3D coupled electro-thermal bioheat): volumetric Joule heating from DepChannel.heat \
         flows through ChipThermalNode and SubstrateTIM (50 um PDMS, R = 500 K/W) into the underlying \
         1.2 x 0.4 x 0.2 mm perfused micro-tissue substrate (Thermal multiphysics Hexa 8) alongside \
         an imposed RF deposition Q_ext = 25 MW/m^3 (a prescribed volumetric heat source standing in for an external RF applicator; \
         it is not derived from the DriveElectrode field, whose Joule heat enters through ChipThermalNode) and arterial boundary walls at T_a = 310.15 K \
         (1D steady Dirichlet RF reference peak T(L/2) = {t0:.2} K).",
        cml = cm_live,
        cmd = cm_dead,
        vl = v_dep_live * 1e3,
        vd = v_dep_dead * 1e3,
        fxo = f_xo[0] * 1e-3,
        t0 = t_center_k,
    );

    let mut b = B::new("3D microfluidic DEP cell sorter - live/dead sorting, electrostatics and bioheat", &desc);

    // Optical-grade transparent PDMS / borosilicate glass & translucent micro-tissue PBR materials
    if let Some(mut m) = find_builtin_material("fused_silica") {
        m.id = "pdms_clear_chip".into();
        m.name = "Optical-Grade Transparent PDMS Microfluidic Chip".into();
        m.color = [212, 236, 248, 255];
        m.appearance = Some(MaterialAppearance {
            color: [212, 236, 248, 255],
            metallic: 0.02,
            roughness: 0.06,
            opacity: 0.28,
            transmission: 0.88,
            ior: 1.41,
            ..Default::default()
        });
        b.p.materials.push(m);
    }
    if let Some(mut m) = find_builtin_material("water_liquid") {
        m.id = "perfused_bio_tissue".into();
        m.name = "Perfused Biological Micro-Tissue Substrate".into();
        m.color = [218, 134, 138, 255];
        m.appearance = Some(MaterialAppearance {
            color: [218, 134, 138, 255],
            metallic: 0.0,
            roughness: 0.45,
            opacity: 0.78,
            transmission: 0.20,
            ior: 1.38,
            ..Default::default()
        });
        b.p.materials.push(m);
    }

    b.note(
        40.0,
        -55.0,
        "Top: 3D CFD Y-channel with live FE-coupled pDEP/nDEP cell sorting (`electro`). Middle: co-located 3D FE electrostatics (`DepChannel`). Bottom: live Joule heating (`heat`) -> `ChipThermalNode` -> `PerfusedTissue` bioheat.",
    );

    // ------------------------------------------------------------------ 3D CFD microfluidic Y-channel + DEP cell sorting
    let cfd = b.add(
        "cfd_domain",
        "MicroChannelCFD",
        420.0,
        120.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(36)),
            ("fluid", ch("Custom")),
            ("rho", n(1000.0)),
            ("nu", n(1.0e-6)),
            ("k", n(0.60)),
            ("cp", n(4182.0)),
            ("beta", n(2.1e-4)),
            ("gravity", no()),
            ("u_inf", fc(0.015)),
            ("dir", v3(1.0, 0.0, 0.0)),
            ("init_flow", yes()),
            ("bc_x", ch("Far field (free stream)")),
            ("bc_y", ch("No-slip walls")),
            ("bc_z", ch("No-slip walls")),
            ("u_ref", n(0.025)),
            ("u_lat", n(0.025)),
            ("precision", ch("FP32")),
            ("frame_px", i(144)),
            ("vol_cells", i(4000)),
        ],
    );
    b.set_geom(cfd, box_asset("MicroChannelCFD", [0.6e-3, 0.0, 0.0], [1.2e-3, 0.4e-3, 0.2e-3], [0.0; 3]));

    let splitter = b.add(
        "cfd_body",
        "OutletSplitter",
        660.0,
        40.0,
        &[("source", ch("Geometry asset")), ("gravity", no())],
    );
    b.set_geom(
        splitter,
        box_asset("OutletSplitter", [1.02e-3, 0.0, 0.0], [0.24e-3, 0.035e-3, 0.18e-3], [0.0; 3]),
    );
    b.p.comp_mut(splitter).unwrap().material = Some("pdms_clear_chip".into());

    // Transparent optical PDMS microfluidic chip enclosure framing MicroChannelCFD
    let chip_stage = b.add("ground", "ChipStage", 660.0, -50.0, &[]);
    let pdms_housing = b.add(
        "body",
        "PDMSChipHousing",
        420.0,
        -50.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(1e-4)),
            ("com", v3(0.0, 0.0, 0.0)),
            ("inertia", v3(1e-9, 1e-9, 1e-9)),
            ("pos", v3(0.6e-3, 0.0, 0.0)),
            ("collide", no()),
        ],
    );
    b.set_geom(
        pdms_housing,
        GeometryAsset {
            name: "PDMSChipHousing".into(),
            dim: GeomDim::D3,
            features: vec![
                geom_union(GeomOp::Box { center: pv3([0.0, 0.0, -0.125e-3]), size: pv3([1.28e-3, 0.48e-3, 0.05e-3]), rot_deg: pv3([0.0; 3]) }),
                geom_union(GeomOp::Box { center: pv3([0.0, 0.0, 0.125e-3]), size: pv3([1.28e-3, 0.48e-3, 0.05e-3]), rot_deg: pv3([0.0; 3]) }),
                geom_union(GeomOp::Box { center: pv3([0.0, -0.22e-3, 0.0]), size: pv3([1.28e-3, 0.04e-3, 0.20e-3]), rot_deg: pv3([0.0; 3]) }),
                geom_union(GeomOp::Box { center: pv3([0.0, 0.22e-3, 0.0]), size: pv3([1.28e-3, 0.04e-3, 0.20e-3]), rot_deg: pv3([0.0; 3]) }),
            ],
            ..Default::default()
        },
    );
    b.p.comp_mut(pdms_housing).unwrap().material = Some("pdms_clear_chip".into());
    let pdms_mount = b.add("fixed_joint", "PDMSStageMount", 540.0, -50.0, &[]);
    b.con(pdms_mount, "A", pdms_housing, "frame");
    b.con(pdms_mount, "B", chip_stage, "frame");

    let live_cells = b.add(
        "cfd_particles",
        "LiveCells_pDEP",
        140.0,
        50.0,
        &[
            ("mode", ch("Two-way coupled (Schiller–Naumann drag)")),
            ("count", i(60)),
            ("rho_p", n(1050.0)),
            ("diameter", n(12.4e-6)),
            ("v0", v3(0.015, 0.0, 0.0)),
            ("restitution", n(0.5)),
            ("seed", i(1)),
            ("region", ch("Box / rectangle")),
            ("center", v3(0.18e-3, 0.0, 0.0)),
            ("size", v3(0.12e-3, 0.08e-3, 0.08e-3)),
            ("stride", i(1)),
            ("dep", yes()),
            ("dep_cm_mode", ch("Direct Re[f_CM]")),
            ("dep_cm_re", n(cm_live)),
            ("dep_eps_r_m", n(78.5)),
        ],
    );
    let dead_cells = b.add(
        "cfd_particles",
        "DeadCells_nDEP",
        140.0,
        170.0,
        &[
            ("mode", ch("Two-way coupled (Schiller–Naumann drag)")),
            ("count", i(60)),
            ("rho_p", n(1050.0)),
            ("diameter", n(12.4e-6)),
            ("v0", v3(0.015, 0.0, 0.0)),
            ("restitution", n(0.5)),
            ("seed", i(2)),
            ("region", ch("Box / rectangle")),
            ("center", v3(0.18e-3, 0.0, 0.0)),
            ("size", v3(0.12e-3, 0.08e-3, 0.08e-3)),
            ("stride", i(1)),
            ("dep", yes()),
            ("dep_cm_mode", ch("Direct Re[f_CM]")),
            ("dep_cm_re", n(cm_dead)),
            ("dep_eps_r_m", n(78.5)),
        ],
    );
    let probe = b.add("cfd_probe", "SorterProbe", 660.0, 170.0, &[("pos", v3(0.85e-3, 0.0, 0.0))]);

    for c in [splitter, live_cells, dead_cells, probe] {
        b.con(c, "domain", cfd, "objects");
    }

    // ------------------------------------------------------------------ 3D electrostatic microfluidic chip (co-located with MicroChannelCFD for live grad(|E|^2) DEP)
    let chip = b.add(
        "fe_solid",
        "DepChannel",
        420.0,
        320.0,
        &[
            ("physics", ch("Scalar field: electrostatics (Tetra 4_P)")),
            ("element", ch("Tetra 4_P (scalar field)")),
            ("eps", n(med.rel_perm * EPS0)),
            ("sigma", n(med.sigma_s_m)),
            ("sigma_tc", n(0.015)),
            ("t_ref", n(mat_bio.t_arterial_k)),
        ],
    );
    let chip_asset = GeometryAsset {
        name: "DepChannel".into(),
        dim: GeomDim::D3,
        features: vec![geom_union(GeomOp::Box {
            center: pv3([0.6e-3, 0.0, 0.0]),
            size: pv3([1.2e-3, 0.4e-3, 0.2e-3]),
            rot_deg: pv3([0.0; 3]),
        })],
        interfaces: vec![
            // Focused narrow upper (+y) drive electrode strip vs broad lower (-y) ground plane -> strong +y grad(|E|^2)
            box_iface("electrode +", [0.35e-3, 0.19e-3, -0.11e-3], [0.75e-3, 0.21e-3, 0.11e-3]),
            plane_iface("electrode 0", [0.0, -0.20e-3, 0.0], [0.0, 1.0, 0.0]),
            vol_region("buffer", [-0.1e-3, -0.25e-3, -0.15e-3], [1.3e-3, 0.25e-3, 0.15e-3]),
        ],
        ..Default::default()
    };
    b.set_geom_mesh(chip, chip_asset, ElemShape::Tet4, 0.12e-3, 0.06e-3, 1.3);
    b.p.comp_mut(chip).unwrap().material = Some("pdms_clear_chip".into());

    let v_plus = b.add(
        "voltage_bc",
        "DriveElectrode",
        140.0,
        320.0,
        &[("V", f(FnSpec::Step { t0: 0.0, y0: 0.0, t1: 0.01, y1: 25.0 }))],
    );
    let v_gnd = b.add("voltage_bc", "GroundElectrode", 660.0, 320.0, &[("V", fc(0.0))]);
    b.con(v_plus, "surface", chip, "electrode +");
    b.con(v_gnd, "surface", chip, "electrode 0");
    b.con(live_cells, "electro", chip, "electro");
    b.con(dead_cells, "electro", chip, "electro");

    // ------------------------------------------------------------------ 3D coupled electro-thermal bioheat substrate (stacked cleanly beneath PDMS chip)
    let chip_th = b.add(
        "th_mass",
        "ChipThermalNode",
        420.0,
        430.0,
        &[("c", n(4.0e-4)), ("T0", n(mat_bio.t_arterial_k))],
    );
    let sub_tim = b.add(
        "th_conduction",
        "SubstrateTIM",
        420.0,
        520.0,
        &[("mode", ch("Thermal resistance")), ("r", n(500.0))],
    );
    let tissue = b.add(
        "fe_solid",
        "PerfusedTissue",
        420.0,
        630.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("k", n(mat_bio.k_w_mk)),
            ("cp", n(mat_bio.cp_j_kgk)),
            ("rho", n(mat_bio.rho_kg_m3)),
            ("T0", n(mat_bio.t_arterial_k)),
        ],
    );
    let tissue_ifaces = vec![
        plane_iface("skin left", [0.0, -0.20e-3, 0.0], [0.0, 1.0, 0.0]),
        plane_iface("skin right", [0.0, 0.20e-3, 0.0], [0.0, 1.0, 0.0]),
        plane_iface("chip top", [0.0, 0.0, -0.15e-3], [0.0, 0.0, 1.0]),
        vol_region("core", [-0.1e-3, -0.25e-3, -0.40e-3], [1.3e-3, 0.25e-3, -0.10e-3]),
    ];
    let mut tissue_asset = solid_box_asset([0.0, -0.20e-3, -0.35e-3], [1.2e-3, 0.20e-3, -0.15e-3], tissue_ifaces, 0.10e-3);
    tissue_asset.name = "PerfusedTissue".into();
    b.set_geom_mesh(tissue, tissue_asset, ElemShape::Hex8, 0.10e-3, 0.10e-3, 1.3);
    b.p.comp_mut(tissue).unwrap().material = Some("perfused_bio_tissue".into());

    let rf_heat = b.add("heat_source", "RfEnergyDeposition", 140.0, 630.0, &[("q", fc(2.5e7))]);
    let perf_l = b.add("temperature_bc", "ArterialWallL", 660.0, 590.0, &[("T", fc(310.15))]);
    let perf_r = b.add("temperature_bc", "ArterialWallR", 660.0, 670.0, &[("T", fc(310.15))]);
    b.con(chip, "heat", chip_th, "node");
    b.con(sub_tim, "a", chip_th, "node");
    b.con(sub_tim, "b", tissue, "chip top");
    b.con(rf_heat, "region", tissue, "core");
    b.con(perf_l, "surface", tissue, "skin left");
    b.con(perf_r, "surface", tissue, "skin right");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.integrator = Integrator::EulerImplicitLinearized;
    s.gravity = [0.0; 3];
    s.solver_qr = false;
    s.t_end = 0.08;
    s.dt = 2e-3;
    s.out_dt = 2e-3;
    b.p
}
