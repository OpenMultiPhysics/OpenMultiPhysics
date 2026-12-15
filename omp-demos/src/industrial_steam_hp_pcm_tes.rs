#![allow(unused_imports)]
use super::*;
use omp_core::model::{FnSpec, Project, StudyKind, Value};

/// Industrial high-temperature (~150 °C condensing) R-1233zd(E) heat pump with internal heat
/// exchanger (`ref_ihx`), pressurized hot-water industrial process-heat loop (`hyd_*`), and a
/// 1D Stefan-front latent-heat phase-change thermal energy storage slab (`th_pcm_slab`) for
/// load-shifted industrial steam / process heat.
///
/// Analytic / reference checks:
/// - R-1233zd(E) (GWP ≈ 1, critical point 166.7 °C / 35.7 bar; Akasaka & Lemmon 2022 Helmholtz EOS)
///   lifts 90 °C industrial waste heat to ~145–150 °C condensing with an internal heat exchanger (ε = 0.25).
/// - Pressurized industrial process-water loop (`Water` at 6.0 bar absolute, T_sat = 158.8 °C > 150 °C)
///   transfers condenser heat via `CondenserHTF` and `TES_ChargeHX` into the 1D PCM storage slab.
/// - 1D Stefan-front PCM slab (`SteamPCM_Slab`, `th_pcm_slab`): `area = 1.5 m^2`, `thickness = 0.04 m`,
///   `n = 20` finite-volume cells, `rho = 1000 kg/m^3` (`m = 60.0 kg`), melting at `T_m = 140 °C`
///   (`413.15 K`, `dt_mushy = 4 K`, `L = 220 kJ/kg`, `k_s = 1.2 W/(m·K)`, `k_l = 1.0 W/(m·K)`) gives
///   exact latent capacity `m·L = 13.2 MJ` and resolves the propagating melting/solidification front.
/// - Scheduled tariff + demand profile: 0–3600 s off-peak charging (3000 rpm compressor melts the slab
///   from face `a` toward face `b` while supplying continuous 125 °C process steam); 3600–7200 s
///   peak-tariff turndown (600 rpm compressor) where freezing along the 140 °C plateau sustains process
///   heat delivery through face `b` and `TESManifold`.
/// - Energy conservation: ∫ Q_cond dt + ∫ P_pump dt = ΔE_HTF + ΔE_slab (sensible + latent) + ∫ Q_process dt.
pub fn build() -> Project {
    let mut b = B::new(
        "Industrial 150 C heat pump with PCM thermal storage - R-1233zd(E) charge and discharge",
        "High-temperature industrial R-1233zd(E) heat pump (Akasaka & Lemmon 2022 Helmholtz EOS, GWP ~ 1, \
T_crit = 166.7 °C) coupled via a pressurized 6 bar hot-water process loop (hyd_tank, hyd_pump, \
hyd_cold_plate) to a 20-cell 1D Stefan-front phase-change thermal energy storage slab (th_pcm_slab, \
1.5 m² × 40 mm, 60 kg, T_m = 140 °C = 413.15 K, ΔT_mushy = 4 K, L = 220 kJ/kg -> 13.2 MJ latent capacity, \
k_s = 1.2 / k_l = 1.0 W/(m·K)). \
A 36 cm³ compressor (η_is = 0.75, η_motor = 0.92, f_loss = 0.08) lifts 90 °C industrial waste water \
(0.5 kg/s) through InternalHX (ref_ihx, ε = 0.25) and SteamCondenser into the 6 bar pressurized HTF loop, \
which heats TESManifold and charges face 'a' of SteamPCM_Slab while supplying a 125 °C ProcessSteamHeader \
from both TESManifold and slab face 'b'. During the 0–3600 s off-peak charge window (3000 rpm), the \
melting front advances across the 20 slab cells along the 138–142 °C plateau; at 3600 s the compressor \
turns down to 600 rpm for peak-tariff discharge and the solidifying slab sustains process heat delivery. \
Analytic checks: latent capacity m·L = 60 × 220 kJ = 13.2 MJ; Carnot COP_h between 82 °C and 148 °C \
is 421 / 66 = 6.38 (cycle COP_h ~ 3.2–3.7); thermal energy closes across HTF loop, PCM slab, and load.",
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
            ("ua", n(2200.0)),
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
            ("ua", n(1800.0)),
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
            ("ua", n(1400.0)),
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
    let tes_hx = b.add("th_conduction", "TES_HX", 760.0, -210.0, &[("mode", ch("Thermal conductance")), ("g", n(1200.0))]);
    let pcm_slab = b.add(
        "th_pcm_slab",
        "SteamPCM_Slab",
        940.0,
        -210.0,
        &[
            ("area", n(1.5)),
            ("thickness", n(0.04)),
            ("n", i(20)),
            ("rho", n(1000.0)), // 1.5 * 0.04 * 1000 = 60.0 kg -> 13.2 MJ latent capacity
            ("t_melt", n(413.15)), // 140 °C melting plateau
            ("dt_mushy", n(4.0)),
            ("latent", n(220_000.0)),
            ("t_hyst", n(0.0)),
            ("cp_s", n(1800.0)),
            ("cp_l", n(2200.0)),
            ("k_s", n(1.2)),
            ("k_l", n(1.0)),
            ("T0", n(403.15)), // 130 °C initial solid state
        ],
    );
    let proc_slab_link = b.add("th_conduction", "SlabDischargeLink", 1120.0, -210.0, &[("mode", ch("Thermal conductance")), ("g", n(160.0))]);
    let proc_direct = b.add("th_conduction", "ProcessDirectLink", 940.0, -90.0, &[("mode", ch("Thermal conductance")), ("g", n(100.0))]);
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
