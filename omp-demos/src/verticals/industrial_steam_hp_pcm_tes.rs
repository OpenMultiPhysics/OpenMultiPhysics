use crate::prelude::*;

/// Industrial high-temperature R-1233zd(E) heat pump (pilot scale, about 7 kW) with internal heat exchanger, a 6 bar
/// pressurized-water loop, a 1D latent-heat storage slab (`th_pcm_slab`) and a 125 °C process heat sink, over one hour
/// of off-peak charging and one hour of turned-down operation.
///
/// Reference checks:
/// - R-1233zd(E): critical point 166.5 °C and 36 bar (Akasaka & Lemmon 2022 equation of state).
/// - Water at 6 bar boils at 158.8 °C.
/// - Slab: 6 m2 x 15 mm x 1000 kg/m3 = 90 kg, L = 220 kJ/kg, so 19.8 MJ of latent capacity, melting at 140 °C (4 K
///   range, k = 1.2 / 1.0 W/(m K)). A generic storage material, not a specific product.
pub fn build() -> Project {
    let mut b = B::new(
        "Industrial 150 C heat pump with PCM thermal storage - R-1233zd(E) charge and discharge",
        "Can a heat pump with a latent-heat store keep a 125 °C process supplied while it is turned down in the peak \
tariff hours? A pilot-scale R-1233zd(E) heat pump lifts 90 °C waste water to about 150 °C; the plots show the \
condensing temperature, the COP, the liquid fraction of the store and the heat to the process.\n\n\
Model: 36 cm³ compressor (isentropic efficiency 0.75) with internal heat exchanger, condenser into a 6 bar water \
loop, and a 20-cell phase-change slab (6 m² × 15 mm, 90 kg, melting at 140 °C, 19.8 MJ latent). The process is a \
125 °C temperature that takes heat from the loop and from the back of the slab (no steam is generated in the model). \
3000 rpm for the first hour, 600 rpm for the second.\n\n\
Results: during charging the condensing temperature rises from 137 to 156 °C and the COP falls from about 3.7 to 2.7 \
(Carnot between 85 and 156 °C is 6.0). The slab reaches a liquid fraction of 0.54 (10.6 MJ). After the turndown the \
condensing temperature settles near 147 °C at COP 3.3, the heat pump gives 1.3 kW and the freezing slab helps to keep \
about 2.2 kW going to the process; the store returns about 2 MJ in that hour. The water stays below 151 °C, under its \
boiling point of 158.8 °C.",
    );

    // Off-peak charge (0-3600 s @ 3000 rpm) -> peak-tariff turndown (3600-7200 s @ 600 rpm)
    let rpm_sched = FnSpec::Table {
        pts: vec![
            [0.0, 3000.0],
            [3580.0, 3000.0],
            [3620.0, 600.0],
            [7200.0, 600.0],
        ],
    };

    // ------------------------------------------------------------------ R-1233zd(E) high-temp heat pump
    let comp = b.add(
        "ref_compressor",
        "HT_Compressor",
        100.0,
        360.0,
        &[
            ("fluid", ch("R-1233zd(E)")),
            ("model", ch("Quasi-steady cycle")),
            ("disp", n(36.0)),
            ("eta_is", n(0.75)),
            ("f_loss", n(0.08)),
            ("eta_motor", n(0.92)),
            ("closure", ch("Condenser subcooling")),
            ("subcool", n(5.0)),
            ("drive", ch("Speed over time")),
            ("rpm", f(rpm_sched)),
        ],
    );
    let cond = b.add(
        "ref_condenser",
        "SteamCondenser",
        380.0,
        240.0,
        &[
            ("secondary", ch(omp_core::refrig::SECONDARY[1])),
            ("ua", n(4400.0)),
            ("ua1", n(0.45)),
            ("vol", n(0.8)),
        ],
    );
    let ihx = b.add("ref_ihx", "InternalHX", 660.0, 360.0, &[("eps", n(0.25))]);
    let txv = b.add(
        "ref_valve",
        "ExpansionValve",
        920.0,
        360.0,
        &[("mode", ch("Thermostatic (superheat setpoint)")), ("superheat", n(5.0))],
    );
    let evap = b.add(
        "ref_evaporator",
        "WasteHeatEvap",
        660.0,
        520.0,
        &[
            ("ua", n(1800.0)),
            ("ua1", n(0.45)),
            ("vol", n(1.0)),
            ("flow", n(0.5)),
            ("cp", n(4200.0)),
            ("arrangement", ch("Counter flow")),
            ("T_in", fc(363.15)), // 90 °C industrial waste heat
        ],
    );

    b.con(comp, "out", cond, "in");
    b.con(cond, "out", ihx, "hot_in");
    b.con(ihx, "hot_out", txv, "in");
    b.con(txv, "out", evap, "in");
    b.con(evap, "out", ihx, "cold_in");
    b.con(ihx, "cold_out", comp, "in");

    // ------------------------------------------------------------------ Pressurized 6 bar industrial process-water HTF loop
    let cond_wall = b.add("th_mass", "CondWall", 380.0, 120.0, &[("c", n(12_000.0)), ("T0", n(405.15))]);
    let htf_tank = b.add(
        "hyd_tank",
        "HTF_Pressurizer",
        100.0,
        0.0,
        &[("fluid", ch("Water")), ("p", n(6.0)), ("T0", n(405.15)), ("v_tank", n(80.0))],
    );
    let htf_pump = b.add(
        "hyd_pump",
        "ProcessPump",
        240.0,
        0.0,
        &[
            ("speed", fc(2600.0)),
            ("h0", n(12.0)),
            ("q_max", n(60.0)),
            ("q_bep", n(30.0)),
            ("eta_peak", n(0.68)),
            ("eta_motor", n(0.90)),
        ],
    );
    let cond_htf = b.add(
        "hyd_cold_plate",
        "CondenserHTF",
        400.0,
        0.0,
        &[
            ("mode", ch("Bench (rated conductance)")),
            ("ua", n(3600.0)),
            ("q_rated", n(25.0)),
            ("dp_rated", n(12.0)),
            ("vol", n(1500.0)),
            ("T0", n(405.15)),
        ],
    );
    let tes_htf = b.add(
        "hyd_cold_plate",
        "TES_ChargeHX",
        600.0,
        0.0,
        &[
            ("mode", ch("Bench (rated conductance)")),
            ("ua", n(3000.0)),
            ("q_rated", n(25.0)),
            ("dp_rated", n(12.0)),
            ("vol", n(1500.0)),
            ("T0", n(405.15)),
        ],
    );
    let htf_ret = b.add("hyd_junction", "HTF_Return", 800.0, 0.0, &[("vol", n(1.0)), ("T0", n(404.15))]);

    b.con(htf_tank, "node", htf_pump, "in");
    b.con(htf_pump, "out", cond_htf, "in");
    b.con(cond_htf, "out", tes_htf, "in");
    b.con(tes_htf, "out", htf_ret, "node");
    b.con(htf_ret, "node", htf_tank, "node");
    b.con(cond, "heat", cond_wall, "node");
    b.con(cond_htf, "heat", cond_wall, "node");

    // ------------------------------------------------------------------ 1D Stefan-front PCM slab TES & process steam header
    let manifold = b.add("th_mass", "TESManifold", 600.0, -130.0, &[("c", n(20_000.0)), ("T0", n(403.15))]);
    let tes_hx = b.add("th_conduction", "TES_HX", 760.0, -210.0, &[("mode", ch("Thermal conductance")), ("g", n(2400.0))]);
    let pcm_slab = b.add(
        "th_pcm_slab",
        "SteamPCM_Slab",
        940.0,
        -210.0,
        &[
            ("area", n(6.0)),
            ("thickness", n(0.015)),
            ("n", i(20)),
            ("rho", n(1000.0)), // 6 * 0.015 * 1000 = 90 kg, 19.8 MJ latent capacity
            ("t_melt", n(413.15)), // 140 °C melting plateau
            ("dt_mushy", n(4.0)),
            ("latent", n(220_000.0)),
            ("t_hyst", n(0.0)),
            ("cp_s", n(1800.0)),
            ("cp_l", n(2200.0)),
            ("k_s", n(1.2)),
            ("k_l", n(1.0)),
            ("T0", n(410.15)), // 137 °C, just below the melting range
        ],
    );
    let proc_slab_link = b.add("th_conduction", "SlabDischargeLink", 1120.0, -210.0, &[("mode", ch("Thermal conductance")), ("g", n(120.0))]);
    let proc_direct = b.add("th_conduction", "ProcessDirectLink", 940.0, -90.0, &[("mode", ch("Thermal conductance")), ("g", n(40.0))]);
    let proc_sink = b.add("th_temperature", "ProcessSteamHeader", 1160.0, -90.0, &[("T", fc(398.15))]); // 125 °C process steam

    b.con(tes_htf, "heat", manifold, "node");
    b.con(manifold, "node", tes_hx, "a");
    b.con(tes_hx, "b", pcm_slab, "a");
    b.con(pcm_slab, "b", proc_slab_link, "a");
    b.con(proc_slab_link, "b", proc_sink, "node");
    b.con(manifold, "node", proc_direct, "a");
    b.con(proc_direct, "b", proc_sink, "node");

    b.note(100.0, -260.0, "R-1233zd(E) 150 C High-Temp Heat Pump + 6 bar Pressurized Water Loop + 1D Stefan-Front PCM Slab");

    let s = &mut b.p.study;
    s.kind = StudyKind::Transient;
    s.t_end = 7200.0;
    s.dt = 10.0;
    s.out_dt = 30.0;
    s.gravity = [0.0; 3];
    b.p
}
