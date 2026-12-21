use crate::prelude::*;
use omp_core::materials::{MaterialAppearance, find_builtin_material};

fn push_pbr_mat(b: &mut B, base_id: &str, id: &str, name: &str, app: MaterialAppearance) {
    if let Some(mut m) = find_builtin_material(base_id) {
        m.id = id.into();
        m.name = name.into();
        m.color = app.color;
        m.appearance = Some(app);
        b.p.materials.push(m);
    }
}

/// Coupled 5-stage CMOS ring oscillator on a 3D FE silicon die cooled by a heatsink and 3D CFD airflow.
///
/// Five 180 nm CMOS inverter stages (`W_n = 10 um`, `W_p = 30 um`, `C_L = 500 pF`, `V_DD = 2.5 V`,
/// `f_osc ~ 1 MHz`) dissipate `P_dyn ~ 5 * C_L * V_DD^2 * f_osc ~ 15.6 W` into the painted `hotspot`
/// face of a `1.0 x 1.0 x 0.1 mm` silicon `fe_solid` die (`rho = 2330 kg/m^3`, `k = 148 W/(m*K)`,
/// `cp = 700 J/(kg*K)`, `C_die = 1.63e-4 J/K`). Heat conducts through a `2.0 K/W` TIM (`th_conduction`)
/// into a `1e-4 J/K` heatsink mass cooled by 3D `omp-lbm` airflow (`cfd_body` correlation,
/// `h*A ~ 1.4 W/K` at nominal 5 m/s). As `T_j` rises by `Delta T_j = P * R_th ~ 40 K`, carrier mobility drops as
/// `mu(T) ~ T^(-1.5)` (`k_mu = 1.5`), measurably slowing `f_osc(T_j)` relative to the `t = 0` isothermal start.
/// Cases compare nominal forced-air cooling (`u_inf = 5.0 m/s`) against a degraded airflow / fan-fault case (`u_inf = 0.5 m/s`).
pub fn build() -> Project {
    let mut b = B::new(
        "CMOS ring oscillator on 3D FE silicon die with CFD heatsink cooling",
        "Electro-thermal-fluid co-simulation: a 5-stage 180 nm CMOS ring oscillator (W_n = 10 µm, W_p = 30 µm, C_L = 500 pF, V_DD = 2.5 V, f_osc ≈ 1 MHz, P ≈ 15.6 W) injects switching losses via all 10 MOSFET heat interfaces into the painted hotspot face of a 1.0 × 1.0 × 0.1 mm 3D FE silicon die (Hexa 8, k = 148 W/(m·K)). Heat conducts through a 2 K/W interface (TIM) to a C11000 copper micro-fin heatsink cooled by 3D `omp-lbm` airflow (h·A ≈ 1.4 W/K at 5 m/s nominal). Analytic check: ΔT_j ≈ P·R_th ≈ 40 K lowers carrier mobility μ(T) ∝ T^(−1.5), measurably reducing f_osc(T_j) compared to the t = 0 cold baseline. Cases compare: (1) Nominal Forced-Air Cooling (u_inf = 5.0 m/s, original defaults) and (2) Degraded Airflow / Fan Fault Thermal Throttling (u_inf = 0.5 m/s).",
    );
    // Microelectronics PBR material palette: iridescent dark-gray silicon die, C11000 copper micro-fin heatsink, green FR-4 solder mask, gold bond pads
    push_pbr_mat(
        &mut b,
        "silicon",
        "iridescent_silicon_die",
        "Iridescent Dark-Gray Monocrystalline Silicon Die",
        MaterialAppearance { color: [48, 56, 68, 255], metallic: 0.88, roughness: 0.14, ..Default::default() },
    );
    push_pbr_mat(
        &mut b,
        "cu_c11000",
        "c11000_microfin_heatsink",
        "C11000 Copper Heat Spreader / Micro-Fin Heatsink",
        MaterialAppearance { color: [206, 130, 82, 255], metallic: 0.94, roughness: 0.22, ..Default::default() },
    );
    push_pbr_mat(
        &mut b,
        "fr4_tg170",
        "fr4_soldermask_green",
        "Solder-Mask Green FR-4 PCB Substrate",
        MaterialAppearance { color: [26, 98, 52, 255], metallic: 0.02, roughness: 0.44, ..Default::default() },
    );
    push_pbr_mat(
        &mut b,
        "cu_c11000",
        "gold_bond_pads",
        "Electroless Gold Wire-Bond Pads",
        MaterialAppearance { color: [228, 184, 68, 255], metallic: 0.96, roughness: 0.16, ..Default::default() },
    );

    let vdd = b.add("el_vsource", "Vdd", 80.0, 60.0, &[("wave", ch("DC")), ("dc", n(2.5))]);
    let idd = b.add("el_ammeter", "Idd", 240.0, 60.0, &[]);
    let istart = b.add(
        "el_isource",
        "Istart",
        80.0,
        220.0,
        &[
            ("wave", ch("Pulse")),
            ("v1", n(0.0)),
            ("v2", n(1e-3)),
            ("rise", n(1e-9)),
            ("fall", n(1e-9)),
            ("width", n(50e-9)),
            ("period", n(0.0)),
        ],
    );
    let gnd1 = b.add("el_ground", "GND1", 80.0, 360.0, &[]);

    let mut pmos = Vec::with_capacity(5);
    let mut nmos = Vec::with_capacity(5);
    let mut caps = Vec::with_capacity(5);
    for k in 0..5 {
        let x = 260.0 + 180.0 * k as f32;
        let mp = b.add(
            "el_pmos",
            &format!("MP{}", k + 1),
            x,
            130.0,
            &[("preset", ch("Generic 180 nm PMOS")), ("w", n(3e-6)), ("mult", n(10.0))],
        );
        let mn = b.add(
            "el_nmos",
            &format!("MN{}", k + 1),
            x,
            270.0,
            &[("preset", ch("Generic 180 nm NMOS")), ("w", n(1e-6)), ("mult", n(10.0))],
        );
        let c = b.add("el_capacitor", &format!("C{}", k + 1), x + 80.0, 380.0, &[("c", n(500e-12))]);
        pmos.push(mp);
        nmos.push(mn);
        caps.push(c);
    }

    let vout = b.add("el_voltmeter", "Vout", 1180.0, 200.0, &[]);
    let gnd2 = b.add("el_ground", "GND2", 620.0, 480.0, &[]);

    // 3D FE silicon die + thermal interface + heatsink + CFD airflow
    let die = b.add(
        "fe_solid",
        "SiliconDie",
        440.0,
        640.0,
        &[
            ("physics", ch("Thermal (multiphysics)")),
            ("element", ch("Hexa 8 (corotational)")),
            ("rho", n(2330.0)),
            ("k", n(148.0)),
            ("cp", n(700.0)),
            ("T0", n(298.15)),
        ],
    );
    b.set_geom_mesh(
        die,
        solid_box_asset(
            [0.0; 3],
            [1e-3, 1e-3, 1e-4],
            vec![
                box_iface("hotspot", [2e-4, 2e-4, -1e-5], [8e-4, 8e-4, 1e-5]),
                plane_iface("top", [0.0, 0.0, 1e-4], [0.0, 0.0, 1.0]),
            ],
            2.5e-4,
        ),
        ElemShape::Hex8,
        2.5e-4,
        2.5e-4,
        1.3,
    );
    if let Some(c) = b.p.comp_mut(die) {
        c.material = Some("iridescent_silicon_die".into());
    }

    let tim = b.add("th_conduction", "TIM", 640.0, 640.0, &[("mode", ch("Thermal resistance")), ("r", n(2.0))]);
    let hs = b.add("th_mass", "Heatsink", 820.0, 640.0, &[("mode", ch("Heat capacity")), ("c", n(1e-4)), ("T0", n(298.15))]);

    let air = b.add(
        "cfd_domain",
        "Airflow",
        1020.0,
        780.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(40)),
            ("u_inf", f(FnSpec::Const { v: 5.0 })),
            ("u_ref", n(5.0)),
            ("bc_x", ch("Far field (free stream)")),
            ("bc_y", ch("No-slip walls")),
            ("bc_z", ch("No-slip walls")),
            ("T0", n(298.15)),
            ("passive_t", Value::Bool(true)),
            ("frame_px", i(160)),
            ("vol_cells", i(0)),
        ],
    );
    b.set_geom(air, box_asset("Airflow", [0.0; 3], [0.04, 0.02, 0.02], [0.0; 3]));
    if let Some(c) = b.p.comp_mut(air) {
        c.fn_exprs.insert("u_inf.const.v".into(), "u_air".into());
    }

    let sink_cfd = b.add(
        "cfd_body",
        "HeatsinkFlow",
        1020.0,
        640.0,
        &[
            ("source", ch("Geometry asset")),
            ("heat", ch("Forced convection correlation (local flow speed)")),
            ("l_char", n(0.01)),
            ("area", n(0.02)),
        ],
    );
    b.set_geom(sink_cfd, box_asset("HeatsinkFlow", [0.0; 3], [0.01, 0.005, 0.005], [0.0; 3]));
    if let Some(c) = b.p.comp_mut(sink_cfd) {
        c.material = Some("c11000_microfin_heatsink".into());
    }

    // Electrical connections
    b.con(vdd, "p", idd, "p");
    b.con(vdd, "n", gnd1, "p");
    b.con(istart, "n", gnd1, "p");
    b.con(istart, "p", pmos[0], "g");

    for k in 0..5 {
        b.con(idd, "n", pmos[k], "s");
        b.con(pmos[k], "s", pmos[k], "b");
        b.con(pmos[k], "g", nmos[k], "g");
        b.con(pmos[k], "d", nmos[k], "d");
        b.con(nmos[k], "s", nmos[k], "b");
        b.con(nmos[k], "s", gnd2, "p");
        b.con(nmos[k], "d", caps[k], "p");
        b.con(caps[k], "n", gnd2, "p");
        let next = (k + 1) % 5;
        b.con(nmos[k], "d", pmos[next], "g");
        b.con(pmos[k], "heat", die, "hotspot");
        b.con(nmos[k], "heat", die, "hotspot");
    }
    b.con(nmos[4], "d", vout, "p");
    b.con(vout, "n", gnd2, "p");

    // Thermal & CFD connections
    b.con(die, "top", tim, "a");
    b.con(tim, "b", hs, "node");
    b.con(sink_cfd, "heat", hs, "node");
    b.con(sink_cfd, "domain", air, "objects");

    b.p.cases.cases = vec![
        Case { name: "Nominal forced-air cooling (5.0 m/s)".into(), active: true },
        Case { name: "Degraded airflow / fan fault thermal throttling (0.5 m/s)".into(), active: true },
    ];
    b.p.cases.params = vec![CaseParam {
        name: "u_air".into(),
        unit: "m/s".into(),
        description: "free-stream heatsink cooling air speed".into(),
        values: vec![5.0, 0.5],
    }];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 1.5e-3;
    s.dt = 20e-6;
    s.out_dt = 20e-6;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 20;
    s.gravity = [0.0, -9.81, 0.0];
    s.solver_qr = false;
    b.p
}
