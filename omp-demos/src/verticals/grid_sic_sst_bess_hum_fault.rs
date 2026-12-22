use crate::prelude::*;
use omp_core::materials::{MaterialAppearance, find_builtin_material};

/// Transformer core hum model: laminated E-core with clamp frame (about 90 kg) on elastic mounts
/// (80 Hz translational mode, zeta = 0.2) shaken by F = CORE_KF * i_grid^2 (N per A^2, assumed
/// lumped Maxwell / magnetostriction constant of the cell).
const CORE_MASS: f64 = 90.0;
const CORE_KT: f64 = 2.27e7;
const CORE_CT: f64 = 1.8e4;
const CORE_KF: f64 = 0.1;

fn push_pbr_mat(
    b: &mut B,
    base_id: &str,
    id: &str,
    name: &str,
    color: [u8; 4],
    metallic: f32,
    roughness: f32,
) {
    if let Some(mut m) = find_builtin_material(base_id) {
        m.id = id.into();
        m.name = name.into();
        m.color = color;
        m.appearance = Some(MaterialAppearance {
            color,
            metallic,
            roughness,
            ..Default::default()
        });
        b.p.materials.push(m);
    }
}

fn cad_union(name: &str, shapes: Vec<(&str, GeomOp)>) -> GeometryAsset {
    let features: Vec<GeomFeature> = shapes
        .into_iter()
        .enumerate()
        .map(|(i, (fname, shape))| GeomFeature {
            id: (i + 1) as u32,
            name: fname.into(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape,
        })
        .collect();
    let next_feature_id = (features.len() + 1) as u32;
    GeometryAsset {
        name: name.into(),
        dim: GeomDim::D3,
        features,
        next_feature_id,
        ..Default::default()
    }
}

/// 1 MW modular 20 kHz SiC Solid-State Transformer (SST) and grid-scale BESS bay with `dq0`
/// SRF-PLL LVRT fault detection, solid-state circuit breaker (SSCB) interruption, liquid cold-plate
/// thermal management, medium-frequency transformer core loss & WBM hum vibro-acoustics, and
/// SiC bond-wire + BESS Li-ion capacity-fade lifetime monitors.
///
/// Architecture: 13.8 kV (line-line RMS, 60 Hz) medium-voltage grid with $N = 30$ series input
/// cells per phase (460 V L-L RMS / 375.6 V phase peak per cell, 33.3 kW per cell-equivalent ->
/// 1.00 MW cabinet). Each cell runs a 20 kHz 1200 V SiC MOSFET active front end (AFE) holding an
/// 800 V DC link into a 20 kHz SiC dual active bridge (DAB, 1:1 medium-frequency isolation
/// transformer) feeding an 800 V BESS string through a solid-state circuit breaker (`SSCB`).
///
/// Analytic checks:
/// - Pre-fault ($t < 0.032\text{ s}$): `GridSupervisor` holds nominal 375.6 V peak 60 Hz; `PLL`
///   locks to 60.00 Hz with `Park | out1` ($v_d$) = 375.6 V and `Park | out2` ($v_q$) ≈ 0 V;
///   `SSCB` is closed (`SSCB_Gate` = 12 V) and the DAB regulates `Cout` to 810 V against the
///   800 V BESS string ($\approx 39\text{ A}$ cell charge current, ~32 kW/cell ≈ 0.96 MW cabinet).
/// - During 50% LVRT grid fault ($t \in [0.032, 0.042]\text{ s}$): `GridSupervisor` drops $v_d$
///   to 187.8 V and asserts `fault_active = 1`, commanding `SSCB_Trip` -> `SSCB_Gate = 0 V` so
///   `SSCB` isolates the BESS string cleanly (`Ibess` = 0) while `PLL` retains 60 Hz lock; the
///   three grid sources `MVGridA/B/C` are driven from the supervisor phase voltages through signal
///   actuators, so the sag really reaches the AFE and DC link (grid current collapses with the
///   isolated load); after fault clearing at $t = 0.042\text{ s}$, `SSCB` recloses and resumes
///   power transfer. Case 2 sets the fault time beyond the run (healthy grid).
/// - Thermal & hum vibro-acoustics: all three SiC converter bridges (`SiC_AFE`, `DAB_Pri`,
///   `DAB_Sec`), the medium-frequency isolation transformer (`MF_HFT`, $R_{\text{core}} = 1420\;\Omega$
///   $\implies P_{\text{core}} = 800^2 / 1420 \approx 451\text{ W/cell}$ plus Litz winding $I^2 R(T)$
///   losses with copper $\alpha = 0.0039\text{ K}^{-1}$), and `BESS_String` wire directly via their
///   `heat` interfaces to the liquid-cooled `BESS_ColdBlock` cold-plate node (`ConverterColdPlate` +
///   `DryCooler`), giving full two-way temperature feedback into the SiC Foster junction models and
///   transformer winding resistances.
/// - Hum: the E-core body `MFTransformerCore3D` (90 kg) rides on elastic mounts
///   (`CoreIsolationMounts`, 80 Hz translational mode, $\zeta = 0.2$) and is shaken along y by
///   $F = k_F\,i_{\text{grid}}^2$ with the assumed lumped Maxwell / magnetostriction constant
///   $k_F = 0.1\text{ N/A}^2$ (a linear actuator in force mode, `CoreMagForce`, driven by
///   `LineCurrentA` -> `CurrentSquared` -> `HumForceAct`). With $I_{\text{pk}} \approx 50\text{ A}$
///   the 60 Hz line current gives $F = 125\text{ N}$ mean plus a 125 N line at 120 Hz; the mount
///   response at 120 Hz is $|Z| = 3.2\times10^7\text{ N/m}$, so the core moves at
///   $\approx 3\text{ mm/s}$. The WBM radiates from the CAD surface of that body
///   (`MF_CoreRadiator`, normal velocity from `MFTransformerCore3D | velocity y`, hybrid FE-WB
///   domain) to microphones 1 m from the core, on and off the force axis. The cabinet panels are
///   not scatterers.
/// - Durability: `AFE_BondWires` evaluates SiC MOSFET power-cycling damage (Bayerer CIPS 2008) from
///   `SiC_AFE` junction temperature, and `BESS_SOH` tracks Wang/Schmalstieg Li-ion capacity fade.
pub fn build() -> Project {
    let mut b = B::new(
        "1 MW SiC solid-state transformer and BESS bay - LVRT fault, cooling, hum and lifetime",
        "Grid-scale 1 MW modular medium-frequency SiC Solid-State Transformer (SST) + BESS bay with dq0 LVRT fault protection, liquid cold-plate cooling, transformer hum acoustics, and component lifetime monitors (Transient study, 0.050 s, two cases: LVRT sag and healthy grid). One balanced three-phase power-cell slice represents 1/30 of a 13.8 kV (60 Hz) 30-cell input-series/output-parallel (ISOP) SST cabinet (460 V L-L RMS / 375.6 V phase peak per cell, ~33 kW/cell = 1 MW cabinet): 1 mH boost inductors -> 20 kHz 1200 V / 360 A SiC MOSFET Active Front End (AFE, Foster junction thermal model) holding an 800 V DC link -> 20 kHz SiC Dual Active Bridge (DAB) with a 1:1 medium-frequency isolation transformer (el_transformer: L1 = 5 mH, k = 0.995 giving 50 µH short-circuit leakage, 7.5 mΩ primary/secondary Litz resistances with copper α = 0.0039 /K, R_core = 1420 Ω dissipating ~451 W/cell core loss at 800 V) -> 1 mF output bus -> Solid-State Circuit Breaker (SSCB) -> 800 V BESS string (210 NMC cells in series at 60% SOC). In the control lane, a Grid Fault block injects a 50% LVRT voltage sag on t = 32–42 ms into the three grid sources, tracked by an SRF-PLL and abc->dq0 Park transform while tripping the SSCB gate to isolate the BESS during the sag and reclosing after fault clear. In the thermal and acoustic lanes, all three SiC power converters (SiC_AFE, DAB_Pri, DAB_Sec), MF_HFT, and BESS_String wire directly through their `heat` interfaces to the liquid-cooled cold-plate thermal mass (BESS_ColdBlock -> ConverterColdPlate -> DryCooler) for two-way loss and case/winding temperature coupling. The three grid sources MVGridA/B/C are commanded from the Grid Fault phase voltages (signal actuators), so the sag reaches the converters and the SSCB trip is a consequence of the sag, not only of the PLL signal. The transformer core is a 90 kg body on elastic mounts (80 Hz mode, damping ratio 0.2) shaken by F = k_F·i_grid² (k_F = 0.1 N/A² assumed Maxwell / magnetostriction constant; i_grid = 60 Hz boost-inductor current, I_pk ~ 50 A gives 125 N mean + 125 N at 120 Hz, core velocity ~ 3 mm/s). A 3D hybrid FE-WB acoustic model radiates from the CAD surface of that core body (Fourier-transformed core velocity, 120–600 Hz) to three microphones 1 m from the core (0, 30 and 60 degrees off the force axis; the pressure falls with cos of the angle, a dipole); the cabinet panels are not modelled as scatterers. Two cases: the 50 % sag, and a healthy grid whose hum spectrum shows the clean 120 Hz line without the broadband content of the sag edges. Life monitors compute SiC AFE bond-wire cycling (Bayerer) and BESS capacity fade (Wang/Schmalstieg).",
    );

    b.note(
        40.0,
        -60.0,
        "Top: dq0 SRF-PLL & LVRT fault supervisor tripping SSCB (32–42 ms sag). Middle: 1 MW (30-cell) 20 kHz SiC SST (AFE + DAB + MF_HFT) -> SSCB -> 800 V BESS. Bottom: direct-coupled liquid cold-plate cooling, transformer core on elastic mounts shaken by the line-current force, 3D WBM hum radiated from the core surface & life monitors.",
    );

    let dev_sic = ("mosfet", ch("Generic 1200 V / 360 A SiC MOSFET module (12 × 30 A)"));
    let sw = ch("Switching (PWM, power devices)");

    // ------------------------------------------------------------------ grid LVRT / PLL / dq0 / SSCB trip lane
    let grid_sup = b.add(
        "ctl_grid_fault",
        "GridSupervisor",
        40.0,
        40.0,
        &[
            ("v_peak", n(375.6)),
            ("freq", n(60.0)),
            ("phase0_deg", n(0.0)),
            ("t_fault", Value::Param("t_fault".into())),
            ("t_clear", Value::Param("t_clear".into())),
            ("v_rem", n(0.5)),
            ("v_neg", n(0.0)),
            ("phase_jump_deg", n(0.0)),
        ],
    );
    let pll = b.add(
        "ctl_pll",
        "PLL",
        280.0,
        10.0,
        &[
            ("f_nom", n(60.0)),
            ("kp", n(180.0)),
            ("ki", n(16000.0)),
            ("normalize", yes()),
            ("v_min", n(1e-3)),
            ("f_min", n(45.0)),
            ("f_max", n(75.0)),
            ("theta0", n(0.0)),
        ],
    );
    let park = b.add(
        "ctl_dq0",
        "Park",
        500.0,
        20.0,
        &[("mode", ch("abc -> dq0")), ("scaling", ch("Amplitude-invariant"))],
    );
    let trip_act = b.add(
        "ctl_actuator",
        "SSCB_Trip",
        740.0,
        80.0,
        &[
            ("target", txt("SSCB_Gate | dc")),
            ("scale", n(-12.0)),
            ("offset", n(12.0)),
            ("u_min", n(0.0)),
            ("u_max", n(12.0)),
        ],
    );

    b.con(grid_sup, "va", pll, "va");
    b.con(grid_sup, "vb", pll, "vb");
    b.con(grid_sup, "vc", pll, "vc");
    b.con(grid_sup, "va", park, "in1");
    b.con(grid_sup, "vb", park, "in2");
    b.con(grid_sup, "vc", park, "in3");
    b.con(pll, "theta", park, "theta");
    b.con(grid_sup, "fault_active", trip_act, "in");

    // ------------------------------------------------------------------ 1/30 MV grid slice + SiC AFE
    // The three phase sources are DC-wave sources whose voltage is commanded sample by sample from
    // the GridSupervisor phase voltages (nominal 375.6 V peak, 60 Hz; 50 % LVRT sag over 32-42 ms),
    // so the sag reaches the AFE, the DC link, the DAB and the SSCB, not only the PLL and Park blocks.
    let mut grid = vec![];
    for (k, (ph, sig)) in [("A", "va"), ("B", "vb"), ("C", "vc")].into_iter().enumerate() {
        let y = 240.0 + 130.0 * k as f32;
        let src = b.add("el_vsource", &format!("MVGrid{ph}"), 40.0, y, &[("wave", ch("DC")), ("dc", n(0.0))]);
        let act = b.add(
            "ctl_actuator",
            &format!("ActGrid{ph}"),
            -120.0,
            y,
            &[
                ("target", txt(&format!("MVGrid{ph} | dc"))),
                ("scale", n(1.0)),
                ("offset", n(0.0)),
                ("u_min", n(-500.0)),
                ("u_max", n(500.0)),
            ],
        );
        b.con(grid_sup, sig, act, "in");
        grid.push(src);
    }
    b.con(grid[0], "n", grid[1], "n");
    b.con(grid[1], "n", grid[2], "n");

    let mut ind = vec![];
    for (k, ph) in ["A", "B", "C"].iter().enumerate() {
        let y = 240.0 + 130.0 * k as f32;
        ind.push(b.add("el_inductor", &format!("Lboost{ph}"), 210.0, y, &[("l", n(1.0e-3)), ("r", n(10.0e-3))]));
    }
    let afe = b.add(
        "el_inverter3",
        "SiC_AFE",
        400.0,
        340.0,
        &[
            ("model", sw.clone()),
            ("device", ch("MOSFET")),
            dev_sic.clone(),
            ("fsw", n(20e3)),
            ("dead", n(0.5e-6)),
            ("carrier", ch("Triangle (centre aligned)")),
            ("vdc_nom", n(800.0)),
            ("thermal", yes()),
            ("r_ca", n(0.12)),
        ],
    );
    let afe_ctl = b.add(
        "el_afe_ctrl",
        "AFE_Ctrl",
        400.0,
        200.0,
        &[
            ("ref", f(FnSpec::Table { pts: vec![[0.0, 720.0], [0.012, 800.0]] })),
            ("l", n(1.0e-3)),
            ("r", n(10.0e-3)),
            ("c_dc", n(2.0e-3)),
            ("f_grid", n(60.0)),
            ("alpha_c", n(450.0)),
            ("alpha_v", n(45.0)),
            ("i_max", n(130.0)),
        ],
    );
    let cdc = b.add("el_capacitor", "Cdc", 560.0, 340.0, &[("c", n(2.0e-3)), ("ic", n(720.0))]);
    let vlink = b.add("el_voltmeter", "Vlink", 560.0, 200.0, &[]);
    let g1 = b.add("el_ground", "GND_grid", 560.0, 490.0, &[]);

    for k in 0..3 {
        b.con(grid[k], "p", ind[k], "p");
        b.con(ind[k], "n", afe, ["a", "b", "c"][k]);
        b.con(afe_ctl, ["a", "b", "c"][k], grid[k], "p");
    }
    b.con(afe_ctl, "n", grid[0], "n");
    b.con(afe_ctl, "cmd", afe, "cmd");
    b.con(afe, "dcp", cdc, "p");
    b.con(afe, "dcn", cdc, "n");
    b.con(vlink, "p", cdc, "p");
    b.con(vlink, "n", cdc, "n");
    b.con(cdc, "n", g1, "p");

    // ------------------------------------------------------------------ 20 kHz SiC DAB + MF transformer
    let hb1 = b.add(
        "el_hbridge",
        "DAB_Pri",
        720.0,
        340.0,
        &[
            ("model", sw.clone()),
            ("device", ch("MOSFET")),
            dev_sic.clone(),
            ("fsw", n(20e3)),
            ("dead", n(0.5e-6)),
            ("thermal", yes()),
            ("r_ca", n(0.12)),
        ],
    );
    // Medium-frequency 1:1 isolation transformer: L1 = 5 mH, k = 0.995 -> L_sc = (1 - k^2)*L1 = 49.9 uH,
    // R1 = R2 = 7.5 mOhm (copper alpha_r = 0.0039 /K), R_core = 1420 Ohm (~451 W/cell core loss at 800 V).
    let xf = b.add(
        "el_transformer",
        "MF_HFT",
        940.0,
        340.0,
        &[
            ("l1", n(5.0e-3)),
            ("ratio", n(1.0)),
            ("k", n(0.995)),
            ("r1", n(7.5e-3)),
            ("r2", n(7.5e-3)),
            ("r_core", n(1420.0)),
            ("alpha_r", n(0.0039)),
            ("T_ref", n(25.0)),
        ],
    );
    let hb2 = b.add(
        "el_hbridge",
        "DAB_Sec",
        1160.0,
        340.0,
        &[
            ("model", sw),
            ("device", ch("MOSFET")),
            dev_sic,
            ("fsw", n(20e3)),
            ("dead", n(0.5e-6)),
            ("thermal", yes()),
            ("r_ca", n(0.12)),
        ],
    );
    let dab_ctl = b.add(
        "el_dab_ctrl",
        "DAB_Ctrl",
        940.0,
        190.0,
        &[
            ("ref", f(FnSpec::Const { v: 810.0 })),
            ("lk", n(50.0e-6)),
            ("ratio", n(1.0)),
            ("c_out", n(1.0e-3)),
            ("alpha_v", n(150.0)),
            ("i_max", n(80.0)),
        ],
    );

    b.con(afe, "dcp", hb1, "dcp");
    b.con(afe, "dcn", hb1, "dcn");
    b.con(hb1, "a", xf, "p1");
    b.con(hb1, "b", xf, "n1");
    b.con(xf, "p2", hb2, "a");
    b.con(xf, "n2", hb2, "b");
    b.con(dab_ctl, "pri", hb1, "cmd");
    b.con(dab_ctl, "cmd", hb2, "cmd");

    // ------------------------------------------------------------------ DC bus + SSCB + 800 V BESS
    let cout = b.add("el_capacitor", "Cout", 1320.0, 340.0, &[("c", n(1.0e-3)), ("ic", n(800.0))]);
    let g2 = b.add("el_ground", "GND_bess", 1320.0, 490.0, &[]);
    let sscb = b.add(
        "el_switch",
        "SSCB",
        1480.0,
        340.0,
        &[("r_on", n(5.0e-3)), ("g_off", n(1.0e-8)), ("vth", n(5.0)), ("diode", no())],
    );
    let sscb_gate = b.add("el_vsource", "SSCB_Gate", 1480.0, 200.0, &[("dc", n(12.0))]);
    let ibess = b.add("el_ammeter", "Ibess", 1630.0, 340.0, &[]);
    let bess = b.add(
        "el_battery",
        "BESS_String",
        1790.0,
        340.0,
        &[
            ("capacity", n(100.0)),
            ("r0", n(1.2e-3)),
            ("n_rc", ch("1 RC pair")),
            ("r1", n(0.5e-3)),
            ("c1", n(2000.0)),
            ("ns", n(210.0)),
            ("np", n(1.0)),
            ("soc0", n(60.0)),
            ("thermal", no()),
            ("alpha_r", n(0.0)),
        ],
    );

    b.con(hb2, "dcp", cout, "p");
    b.con(cout, "n", g2, "p");
    b.con(hb2, "dcn", g2, "p");
    b.con(cout, "p", sscb, "d");
    b.con(sscb_gate, "p", sscb, "g");
    b.con(sscb_gate, "n", sscb, "s");
    b.con(sscb, "s", ibess, "p");
    b.con(ibess, "n", bess, "p");
    b.con(bess, "n", g2, "p");

    // ------------------------------------------------------------------ liquid cold-plate thermal lane (direct converter + MF_HFT + BESS heat coupling)
    let bess_mass = b.add("th_mass", "BESS_ColdBlock", 1080.0, 520.0, &[("c", n(5.35e4)), ("T0", n(298.15))]);
    let tank = b.add("hyd_tank", "CoolantTank", 1320.0, 660.0, &[("T0", n(298.15)), ("v_tank", n(4.0)), ("fluid", ch("Water"))]);
    let pump = b.add(
        "hyd_pump",
        "CoolantPump",
        1520.0,
        660.0,
        &[
            ("speed", f(FnSpec::Const { v: 2600.0 })),
            ("h0", n(8.0)),
            ("q_max", n(50.0)),
            ("q_bep", n(25.0)),
            ("eta_peak", n(0.65)),
        ],
    );
    let cplate = b.add(
        "hyd_cold_plate",
        "ConverterColdPlate",
        1790.0,
        660.0,
        &[
            ("mode", ch("Bench (rated conductance)")),
            ("ua", n(550.0)),
            ("q_rated", n(18.0)),
            ("dp_rated", n(7.0)),
        ],
    );
    let hx = b.add(
        "hyd_hx",
        "DryCooler",
        1980.0,
        660.0,
        &[
            ("secondary", ch("Air stream")),
            ("ua", n(850.0)),
            ("share", n(0.25)),
            ("q_rated", n(18.0)),
            ("dp_rated", n(5.0)),
            ("T_air", f(FnSpec::Const { v: 298.15 })),
            ("air_flow", f(FnSpec::Const { v: 0.9 })),
            ("air_rated", n(0.9)),
        ],
    );
    b.con(afe, "heat", bess_mass, "node");
    b.con(hb1, "heat", bess_mass, "node");
    b.con(xf, "heat", bess_mass, "node");
    b.con(hb2, "heat", bess_mass, "node");
    b.con(bess, "heat", bess_mass, "node");
    b.con(cplate, "heat", bess_mass, "node");
    b.con(tank, "node", pump, "in");
    b.con(pump, "out", cplate, "in");
    b.con(cplate, "out", hx, "in");
    b.con(hx, "out", tank, "node");

    // ------------------------------------------------------------------ 3D WBM transformer hum vibro-acoustics
    // Hybrid FE-WB domain around the transformer core: the FE core box (half sizes) holds the meshed
    // core, a 2-layer FE shell reaches the truncation sphere, outgoing WBM waves carry the field to the
    // microphones 1 m from the core centre.
    let core_c = [-0.25, 0.0, 0.0];
    let air = b.add(
        "ac_domain",
        "CabinetAir",
        240.0,
        640.0,
        &[
            ("adim", ch("3D")),
            ("region", ch("Unbounded with FE near field (3D, hybrid FE–WB)")),
            ("center", v3(core_c[0], core_c[1], core_c[2])),
            ("fe_core", v3(0.28, 0.18, 0.30)),
            ("fe_h", n(0.04)),
            ("fe_layers", i(2)),
            ("radius", n(0.54)),
            ("c", n(343.0)),
            ("rho", n(1.204)),
        ],
    );
    b.set_geom(air, sphere_asset("CabinetAir", core_c, 0.54));
    push_pbr_mat(&mut b, "steel_s355", "sst_slate_blue", "Industrial Slate-Blue SST Cabinet", [48, 88, 132, 255], 0.45, 0.36);
    push_pbr_mat(&mut b, "al_6061_t6", "bess_emerald_rack", "Emerald-White BESS Rack Enclosure", [34, 148, 108, 255], 0.38, 0.34);
    push_pbr_mat(&mut b, "al_6061_t6", "sst_hv_orange", "MV Porcelain/Polymer Bushings & SSCB", [235, 92, 22, 255], 0.22, 0.30);

    let sub_gnd = b.add("ground", "SubstationFloor", 1120.0, 860.0, &[]);
    let add_cad_body = |b: &mut B, name: &str, px: f32, py: f32, mat: &str, asset: GeometryAsset| -> u32 {
        let id = b.add(
            "body",
            name,
            px,
            py,
            &[
                ("mass_mode", ch("Given mass, COM and inertia")),
                ("mass", n(10.0)),
                ("com", v3(0.0, 0.0, 0.0)),
                ("inertia", v3(0.1, 0.1, 0.1)),
                ("pos", v3(0.0, 0.0, 0.0)),
                ("collide", no()),
            ],
        );
        b.set_geom(id, asset);
        b.p.comp_mut(id).unwrap().material = Some(mat.into());
        let fj = b.add("fixed_joint", &format!("{name}Mount"), px, py + 80.0, &[]);
        b.con(fj, "A", id, "frame");
        b.con(fj, "B", sub_gnd, "frame");
        id
    };

    // Industrial slate-blue ribbed 1 MW SiC SST cabinet (cutaway front showing MF core & coils)
    let mut cab_feats: Vec<(&str, GeomOp)> = vec![
        ("CabinetPlinth", GeomOp::Box { center: pv3([-0.25, 0.0, -0.34]), size: pv3([0.62, 0.56, 0.06]), rot_deg: pv3([0.0; 3]) }),
        ("CabinetBackWall", GeomOp::Box { center: pv3([-0.25, 0.26, 0.0]), size: pv3([0.60, 0.03, 0.68]), rot_deg: pv3([0.0; 3]) }),
        ("CabinetLeftWall", GeomOp::Box { center: pv3([-0.54, 0.0, 0.0]), size: pv3([0.03, 0.54, 0.68]), rot_deg: pv3([0.0; 3]) }),
        ("CabinetRoof", GeomOp::Box { center: pv3([-0.25, 0.0, 0.34]), size: pv3([0.62, 0.56, 0.035]), rot_deg: pv3([0.0; 3]) }),
        ("CoolingFanShroud", GeomOp::Torus { center: pv3([-0.56, 0.0, 0.14]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.11), minor: pnum(0.016) }),
    ];
    for k in 0..5usize {
        let ry = -0.20 + 0.10 * k as f64;
        cab_feats.push((
            "RadiatorFin",
            GeomOp::Box { center: pv3([-0.575, ry, -0.10]), size: pv3([0.045, 0.014, 0.36]), rot_deg: pv3([0.0; 3]) },
        ));
    }
    add_cad_body(&mut b, "SSTCabinet3D", 1220.0, 770.0, "sst_slate_blue", cad_union("SSTCabinet3D", cab_feats));

    // Laminated M19 silicon-steel / ferrite medium-frequency E-core inside cabinet
    let core_feats = vec![
        ("BottomYoke", GeomOp::Box { center: pv3([-0.25, 0.0, -0.18]), size: pv3([0.36, 0.14, 0.06]), rot_deg: pv3([0.0; 3]) }),
        ("TopYoke", GeomOp::Box { center: pv3([-0.25, 0.0, 0.18]), size: pv3([0.36, 0.14, 0.06]), rot_deg: pv3([0.0; 3]) }),
        ("LeftLimb", GeomOp::Box { center: pv3([-0.40, 0.0, 0.0]), size: pv3([0.06, 0.14, 0.32]), rot_deg: pv3([0.0; 3]) }),
        ("CenterLimb", GeomOp::Box { center: pv3([-0.25, 0.0, 0.0]), size: pv3([0.09, 0.14, 0.32]), rot_deg: pv3([0.0; 3]) }),
        ("RightLimb", GeomOp::Box { center: pv3([-0.10, 0.0, 0.0]), size: pv3([0.06, 0.14, 0.32]), rot_deg: pv3([0.0; 3]) }),
        ("ClampBarL", GeomOp::Cylinder { a: pv3([-0.44, -0.09, -0.22]), b: pv3([-0.44, -0.09, 0.22]), radius: pnum(0.010) }),
        ("ClampBarR", GeomOp::Cylinder { a: pv3([-0.06, -0.09, -0.22]), b: pv3([-0.06, -0.09, 0.22]), radius: pnum(0.010) }),
    ];
    // The core is not welded: it rides on elastic isolation mounts (bushing, 80 Hz translational
    // mode, zeta ~ 0.2) and is shaken by the low-frequency magnetic force below.
    let core_body = b.add(
        "body",
        "MFTransformerCore3D",
        1420.0,
        770.0,
        &[
            ("mass_mode", ch("Given mass, COM and inertia")),
            ("mass", n(CORE_MASS)),
            ("com", v3(core_c[0], core_c[1], core_c[2])),
            ("inertia", v3(1.60, 2.65, 1.35)),
            ("pos", v3(0.0, 0.0, 0.0)),
            ("collide", no()),
        ],
    );
    let core_geom_id = b.set_geom(core_body, cad_union("MFTransformerCore3D", core_feats));
    b.p.comp_mut(core_body).unwrap().material = Some("m19_silicon_steel".into());
    let core_mount = b.add(
        "bushing",
        "CoreIsolationMounts",
        1420.0,
        850.0,
        &[
            ("type", ch("Generic (6 DOF)")),
            ("loc_mode", ch("Absolute")),
            ("pos", v3(core_c[0], core_c[1], core_c[2])),
            ("kt", v3(CORE_KT, CORE_KT, CORE_KT)),
            ("ct", v3(CORE_CT, CORE_CT, CORE_CT)),
            ("kr", v3(2.0e5, 2.0e5, 2.0e5)),
            ("cr", v3(2.0e3, 2.0e3, 2.0e3)),
        ],
    );
    b.con(core_mount, "A", core_body, "frame");
    b.con(core_mount, "B", sub_gnd, "frame");

    // Low-frequency magnetic force on the core: F = k_F * i_grid^2 along y (front-back), from the
    // 60 Hz grid-side current (Maxwell / magnetostrictive forces scale with the square of the
    // excitation, so a 60 Hz current produces the 120 Hz hum line; the 20 kHz carrier stays far
    // above the audio band).
    let i_line = b.add("ctl_sensor", "LineCurrentA", 1220.0, 900.0, &[("meas", txt("LboostA | current"))]);
    let i_sq = b.add("ctl_math", "CurrentSquared", 1420.0, 900.0, &[("op", ch("Multiply"))]);
    let f_act = b.add(
        "ctl_actuator",
        "HumForceAct",
        1620.0,
        900.0,
        &[
            ("target", txt("CoreMagForce | fn")),
            ("scale", n(CORE_KF)),
            ("offset", n(0.0)),
            ("u_min", n(0.0)),
            ("u_max", n(1.0e4)),
        ],
    );
    // Linear Actuator in force control with a free guide: a pure force along y on the core, reacting
    // on the floor (the force-control set-point 'fn' is the driven input).
    let core_force = b.add(
        "motor_lin",
        "CoreMagForce",
        1820.0,
        900.0,
        &[
            ("mode", ch("Force")),
            ("guide", ch("Free")),
            ("pos", v3(core_c[0], core_c[1], core_c[2])),
            ("axis", v3(0.0, 1.0, 0.0)),
            ("fn", fc(0.0)),
        ],
    );
    b.con(i_line, "out", i_sq, "in1");
    b.con(i_line, "out", i_sq, "in2");
    b.con(i_sq, "out", f_act, "in");
    b.con(core_force, "slider", core_body, "frame");
    b.con(core_force, "guide", sub_gnd, "frame");

    // Wound copper medium-frequency primary/secondary coils & HV busbar risers
    let coil_feats = vec![
        ("PrimaryCoilStack", GeomOp::Cylinder { a: pv3([-0.25, 0.0, -0.125]), b: pv3([-0.25, 0.0, -0.012]), radius: pnum(0.108) }),
        ("SecondaryCoilStack", GeomOp::Cylinder { a: pv3([-0.25, 0.0, 0.012]), b: pv3([-0.25, 0.0, 0.125]), radius: pnum(0.108) }),
        ("CoilRingBot", GeomOp::Torus { center: pv3([-0.25, 0.0, -0.070]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(0.112), minor: pnum(0.014) }),
        ("CoilRingTop", GeomOp::Torus { center: pv3([-0.25, 0.0, 0.070]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(0.112), minor: pnum(0.014) }),
        ("DCBusLinkPos", GeomOp::Box { center: pv3([0.08, -0.06, 0.12]), size: pv3([0.28, 0.022, 0.014]), rot_deg: pv3([0.0; 3]) }),
        ("DCBusLinkNeg", GeomOp::Box { center: pv3([0.08, 0.06, 0.12]), size: pv3([0.28, 0.022, 0.014]), rot_deg: pv3([0.0; 3]) }),
    ];
    add_cad_body(&mut b, "MFTransformerCoils3D", 1620.0, 770.0, "cu_c11000", cad_union("MFTransformerCoils3D", coil_feats));

    // Three 13.8 kV ribbed MV roof bushings & SSCB breaker module
    let mut bush_feats: Vec<(&str, GeomOp)> = vec![
        ("SSCBModule", GeomOp::Box { center: pv3([0.08, 0.0, 0.12]), size: pv3([0.11, 0.22, 0.14]), rot_deg: pv3([0.0; 3]) }),
    ];
    for bx in [-0.42, -0.25, -0.08] {
        bush_feats.push((
            "BushingCone",
            GeomOp::Cone { a: pv3([bx, 0.0, 0.355]), b: pv3([bx, 0.0, 0.56]), ra: pnum(0.036), rb: pnum(0.020) },
        ));
        for sz in [0.40, 0.455, 0.51] {
            bush_feats.push((
                "BushingShed",
                GeomOp::Torus { center: pv3([bx, 0.0, sz]), axis: pv3([0.0, 0.0, 1.0]), major: pnum(0.044), minor: pnum(0.008) },
            ));
        }
        bush_feats.push(("CoronaCap", GeomOp::Sphere { center: pv3([bx, 0.0, 0.575]), radius: pnum(0.022) }));
    }
    add_cad_body(&mut b, "MVBushings3D", 1820.0, 770.0, "sst_hv_orange", cad_union("MVBushings3D", bush_feats));

    // Emerald 800 V BESS battery rack cabinet with 4 stacked modular battery trays & top liquid manifold
    let mut bess_feats: Vec<(&str, GeomOp)> = vec![
        ("BESSPlinth", GeomOp::Box { center: pv3([0.46, 0.0, -0.34]), size: pv3([0.50, 0.54, 0.06]), rot_deg: pv3([0.0; 3]) }),
        ("BESSRearFrame", GeomOp::Box { center: pv3([0.46, 0.25, 0.02]), size: pv3([0.48, 0.03, 0.72]), rot_deg: pv3([0.0; 3]) }),
        ("BESSRoof", GeomOp::Box { center: pv3([0.46, 0.0, 0.38]), size: pv3([0.50, 0.54, 0.035]), rot_deg: pv3([0.0; 3]) }),
        ("CoolantHeader", GeomOp::Cylinder { a: pv3([0.24, -0.18, 0.43]), b: pv3([0.68, -0.18, 0.43]), radius: pnum(0.022) }),
        ("HeaderFlange", GeomOp::Torus { center: pv3([0.68, -0.18, 0.43]), axis: pv3([1.0, 0.0, 0.0]), major: pnum(0.028), minor: pnum(0.006) }),
    ];
    for k in 0..4usize {
        let tz = -0.22 + 0.16 * k as f64;
        bess_feats.push((
            "BESSDrawerTray",
            GeomOp::Box { center: pv3([0.46, -0.02, tz]), size: pv3([0.44, 0.46, 0.12]), rot_deg: pv3([0.0; 3]) },
        ));
    }
    add_cad_body(&mut b, "BESSRack3D", 2020.0, 770.0, "bess_emerald_rack", cad_union("BESSRack3D", bess_feats));
    // The core surface radiates with the Fourier-transformed y-velocity of the simulated core body.
    let core_rad = b.add(
        "ac_obstacle",
        "MF_CoreRadiator",
        240.0,
        770.0,
        &[
            ("bc", ch("Normal velocity (vibrating)")),
            ("vn_src", ch("Study output channel (Fourier transform)")),
            ("vn_ch", txt("MFTransformerCore3D | velocity y")),
            ("vn_dir", v3(0.0, 1.0, 0.0)),
        ],
    );
    b.bind_geom(core_rad, core_geom_id);
    // Microphones 1 m from the core centre in the x-y plane, 0, 30 and 60 degrees off the force
    // axis (y), where a dipole radiates cos(angle) of its on-axis pressure (1, 0.87, 0.5).
    let hum_mic = b.add(
        "ac_mic",
        "CabinetMic1m",
        400.0,
        770.0,
        &[("layout", ch("Point list")), ("points", txt("-0.25 -1 0; 0.25 -0.866 0; 0.616 -0.5 0"))],
    );
    let hum_wbm = b.add(
        "wbm_acoustics",
        "HumAcoustics",
        440.0,
        640.0,
        &[
            ("mode", ch("Acoustic model built on the map")),
            ("f_min", n(120.0)),
            ("f_max", n(600.0)),
            ("n_freq", i(5)),
            ("t_from", n(0.01)),
            ("window", ch("Hann")),
            ("store_fields", yes()),
        ],
    );
    for c in [core_rad, hum_mic] {
        b.con(c, "domain", air, "boundaries");
    }
    b.con(hum_wbm, "model", air, "boundaries");

    // ------------------------------------------------------------------ reliability & SOH monitors
    b.add(
        "ctl_life_bondwire",
        "AFE_BondWires",
        720.0,
        770.0,
        &[
            ("meas", txt("SiC_AFE | leg A high-side junction temperature")),
            ("t_unit", ch("°C")),
            ("model", ch("Bayerer (CIPS 2008)")),
            ("t_on", n(0.02)),
            ("i_foot", n(20.0)),
            ("v_class", n(1200.0)),
            ("d_wire", n(300.0)),
            ("gate", n(0.05)),
        ],
    );
    b.add(
        "ctl_life_battery",
        "BESS_SOH",
        1020.0,
        770.0,
        &[
            ("meas", txt("BESS_String | current (discharge +)")),
            ("t_meas", txt("BESS_ColdBlock | temperature")),
            ("t_unit", ch("K")),
            ("cap_ah", n(100.0)),
            ("eol", n(20.0)),
            ("calendar", yes()),
            ("v_cal", n(3.7)),
        ],
    );

    b.p.cases.cases = vec![
        Case { name: "50 % LVRT sag 32-42 ms, SSCB isolates the BESS".into(), active: true },
        Case { name: "Healthy grid (no sag), clean 120 Hz hum line".into(), active: true },
    ];
    b.p.cases.params = vec![
        CaseParam {
            name: "t_fault".into(),
            unit: "s".into(),
            description: "Start of the 50 % voltage sag (1.0 s = after the end of the run, no fault)".into(),
            values: vec![0.032, 1.0],
        },
        CaseParam {
            name: "t_clear".into(),
            unit: "s".into(),
            description: "End of the voltage sag".into(),
            values: vec![0.042, 1.01],
        },
    ];

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.gravity = [0.0; 3];
    s.circuit.step = 5e-7;
    s.t_end = 0.050;
    s.dt = 2e-5;
    s.out_dt = 2e-5;
    b.p
}
