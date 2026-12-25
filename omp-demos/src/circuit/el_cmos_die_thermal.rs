use crate::prelude::*;
use omp_core::materials::MaterialAppearance;

/// The ring is the lumped equivalent of ARRAY_N identical 5-stage oscillators in parallel (a clock tile):
/// every device has `mult = 10 * ARRAY_N` fingers, every load is `500 pF * ARRAY_N` and the start-up kick is
/// scaled alike, so the frequency of one oscillator is kept and the power is ARRAY_N times larger.
const ARRAY_N: f64 = 500.0;
const MULT: f64 = 10.0 * ARRAY_N;

/// CMOS ring oscillator with die self-heating: circuit, 3D FE die, thermal interface and CFD-cooled heatsink in one run,
/// compressed in time.
///
/// A tile of 500 identical five-stage 180 nm CMOS ring oscillators (total device widths per oscillator 10 um NMOS and
/// 30 um PMOS, `C_L = 500 pF`, `V_DD = 2.5 V`) is simulated as one lumped ring (`mult = 5000`, `C_L = 250 nF`). The ring
/// runs at `f_osc ~ 1.9 MHz` when cold, so `P_dyn ~ 5 * C_L * V_DD^2 * f_osc ~ 14.6 W` (Idd ~ 6 A, ~15 W) goes into the
/// painted `hotspot` face of a `1.0 x 1.0 x 0.1 mm` silicon `fe_solid` die (`rho = 2330 kg/m^3`, `k = 148 W/(m*K)`,
/// `cp = 700 J/(kg*K)`, `C_die = 1.63e-4 J/K`), through a `2.0 K/W` TIM (`th_conduction`) into the heatsink mass cooled
/// by 3D `omp-lbm` airflow (`cfd_body` correlation, `h*A ~ 1.4 W/K` at 5 m/s).
///
/// Scaling: a real die of this size cannot hold 1.25 uF of load (about 9 nF of gate oxide fit on 1 mm^2), and the
/// 10 x 5 x 5 mm copper heatsink has a heat capacity of about 0.86 J/K, not the 1e-4 J/K used here; both are scaled so
/// that 1.5 ms reaches the temperature that takes seconds in reality. The convective area is scaled too: `area` =
/// 0.02 m^2 is 80 times the 2.5e-4 m^2 of the block surface (40 times the 5e-4 m^2 with fins). Real hardware of this
/// size (h ~ 70 W/(m^2 K), h*A ~ 0.035 W/K with fins) could not reject 15 W: it would rise by several hundred kelvin.
///
/// Temperatures at 1.5 ms, from a CPU run with the CFD heatsink replaced by a fixed h*A = 1.4 W/K: transistor junctions
/// +78 K, die mean +41 K, hottest die node +122 K (mesh dependent), heatsink +10 K.
///
/// Carrier mobility drops as `mu(T) ~ T^(-1.5)` (`k_mu = 1.5`) with a threshold shift, so `f_osc` falls from 1.87 MHz
/// at t = 0 to 1.66 MHz (-11 %) at 1.5 ms in the nominal case and to 1.63 MHz (-12.5 %) at 0.5 m/s air speed. Measured
/// on a 0.1 us output grid; the run records every 20 us, so `Vout` is a sparse (aliased) sample of a 0.5 us period
/// waveform. The circuit solver needs `circuit.step = 10 ns`: with the automatic step (about the 20 us study step) the
/// ring stays at its metastable DC point (1.31 V, 53 mW, +0.5 K).
///
/// The board, pads and fins are drawing only (fixed bodies outside the CFD domain objects).
pub fn build() -> Project {
    let mut b = B::new(
        "CMOS ring oscillator with die self-heating (time-compressed benchmark)",
        "How far does a CMOS clock oscillator slow down as it heats its own die? Circuit, 3D FE silicon die, thermal interface and an air-cooled heatsink run together; the plots show die temperature and oscillation frequency, the picture the heatsink over the die on its circuit board.\n\n\
Time-compressed benchmark: the load capacitance and the heatsink heat capacity are scaled so that 1.5 ms reaches the steady temperature that takes seconds in real hardware. The convective area is scaled too (0.02 m², 80 times the surface of the 10 × 5 × 5 mm block, 40 times with fins): real hardware of this size could not reject 15 W this way.\n\n\
Model: 500 identical five-stage 180 nm ring oscillators (total widths 10 µm NMOS, 30 µm PMOS, C_L = 500 pF, V_DD = 2.5 V) as one lumped ring (mult = 5000, C_L = 250 nF; the 10 ns circuit step resolves the ~1.9 MHz oscillation). Its losses (P ≈ 5·C_L·V_DD²·f_osc ≈ 14.6 W) enter the hotspot face of a 1.0 × 1.0 × 0.1 mm Hexa 8 die (k = 148 W/(m·K)), then a 2 K/W interface and a copper heatsink cooled by `omp-lbm` airflow (h·A ≈ 1.4 W/K at 5 m/s).\n\n\
Results: in 1.5 ms the transistor junctions warm by about 80 K (hottest die node about 120 K, heatsink about 10 K); mobility μ(T) ∝ T^(−1.5) and the threshold shift lower the frequency from 1.87 to 1.66 MHz (−11 %) at 5 m/s and to 1.63 MHz (−12.5 %) at 0.5 m/s (from a 0.1 µs output grid). The run stores every 20 µs, so Vout is an aliased sample of the waveform; IddAvg (high-pass of the supply energy, about the supply power in W) follows the frequency instead.",
    );
    // Microelectronics PBR material palette: iridescent dark-gray silicon die, C11000 copper micro-fin heatsink, green FR-4 solder mask, gold bond pads
    b.add_pbr_material("silicon",
        "iridescent_silicon_die",
        "Iridescent Dark-Gray Monocrystalline Silicon Die",
        MaterialAppearance { color: [48, 56, 68, 255], metallic: 0.88, roughness: 0.14, ..Default::default() },
    );
    b.add_pbr_material("cu_c11000",
        "c11000_microfin_heatsink",
        "C11000 Copper Heat Spreader / Micro-Fin Heatsink",
        MaterialAppearance { color: [206, 130, 82, 255], metallic: 0.94, roughness: 0.22, ..Default::default() },
    );
    b.add_pbr_material("fr4_tg170",
        "fr4_soldermask_green",
        "Solder-Mask Green FR-4 PCB Substrate",
        MaterialAppearance { color: [26, 98, 52, 255], metallic: 0.02, roughness: 0.44, ..Default::default() },
    );
    b.add_pbr_material("cu_c11000",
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
            ("v2", n(1e-3 * ARRAY_N)),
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
            &[("preset", ch("Generic 180 nm PMOS")), ("w", n(3e-6)), ("mult", n(MULT))],
        );
        let mn = b.add(
            "el_nmos",
            &format!("MN{}", k + 1),
            x,
            270.0,
            &[("preset", ch("Generic 180 nm NMOS")), ("w", n(1e-6)), ("mult", n(MULT))],
        );
        let c = b.add("el_capacitor", &format!("C{}", k + 1), x + 80.0, 380.0, &[("c", n(500e-12 * ARRAY_N))]);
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
            ("vol_cells", i(16000)),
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

    // drawing only: circuit board, wire-bond pads and the fins on the heatsink block
    let slab = |center: [f64; 3], size: [f64; 3]| GeomOp::Box { center: pv3(center), size: pv3(size), rot_deg: pv3([0.0; 3]) };
    let drawing = [
        ("Board", "fr4_soldermask_green", 1140.0, vec![("Laminate", slab([0.0, 0.0, -3.1e-3], [0.046, 0.036, 1.2e-3]))]),
        (
            "BondPads",
            "gold_bond_pads",
            1280.0,
            (0..12)
                .map(|k| {
                    let x = if k < 6 { -8.5e-3 } else { 8.5e-3 };
                    ("Pad", slab([x, -4.5e-3 + 1.8e-3 * (k % 6) as f64, -2.42e-3], [2.6e-3, 0.8e-3, 0.16e-3]))
                })
                .collect(),
        ),
        (
            "HeatsinkFins",
            "c11000_microfin_heatsink",
            1420.0,
            (0..5).map(|k| ("Fin", slab([0.0, -2.1e-3 + 1.05e-3 * k as f64, 3.8e-3], [0.01, 0.5e-3, 2.7e-3]))).collect(),
        ),
    ];
    for (name, material, x, shapes) in drawing {
        let part = b.add("body", name, x, 820.0, &[("fixed", yes()), ("collide", no())]);
        b.set_geom(part, cad_union(name, shapes));
        if let Some(c) = b.p.comp_mut(part) {
            c.material = Some(material.into());
        }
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

    // Average supply power (W): high-pass of the exactly integrated supply energy, resolves f_osc(T) on the 20 us grid
    let idd_e = b.add("ctl_sensor", "IddEnergy", 420.0, 60.0, &[("meas", txt("Idd | energy"))]);
    let idd_avg = b.add(
        "ctl_filter",
        "IddAvg",
        600.0,
        60.0,
        &[("filter_type", ch("1st-order HP")), ("tau", n(5e-5)), ("gain", n(2e4))],
    );
    b.con(idd_e, "out", idd_avg, "in");

    // Thermal & CFD connections
    b.con(die, "top", tim, "a");
    b.con(tim, "b", hs, "node");
    b.con(sink_cfd, "heat", hs, "node");
    b.con(sink_cfd, "domain", air, "objects");

    b.p.cases.cases = vec![
        Case::new("Nominal forced-air cooling (5.0 m/s)"),
        Case::new("Weak airflow (0.5 m/s)"),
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
    // 10 ns circuit step: about 50 steps per 0.5 us oscillation period (automatic step = study step would not oscillate)
    s.circuit.step = 10e-9;
    s.integrator = Integrator::EulerImplicit;
    s.max_iters = 20;
    s.gravity = [0.0, -9.81, 0.0];
    s.solver_qr = false;
    b.p
}
