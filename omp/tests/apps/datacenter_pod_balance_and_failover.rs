//! AI data-center liquid cooling pod: GPU training workload trace generator & CSV parser,
//! ASHRAE W-class facility-water boundaries, exact parallel manifold hydraulic & energy balance,
//! PUE / ERE / heat-reuse exergy KPIs, and N+1 redundant CDU pump-trip failover transient.

use omp::apps::datacenter::{
    AshraeWClass, PodNetworkSpec, generate_ai_training_trace, parse_workload_csv, simulate_cdu_pump_failover,
    solve_pod_steady, workload_mean_power_w,
};

#[test]
fn ai_workload_trace_and_csv_parser() {
    let trace = generate_ai_training_trace(64, 300.0, 1500.0, 30.0, 0.60, 120.0, 2.0);
    assert_eq!(trace.len(), 61);
    let mean_p = workload_mean_power_w(&trace);
    assert!(
        mean_p > 64.0 * 800.0 && mean_p < 64.0 * 1500.0,
        "mean rack training power {:.1} W out of expected range",
        mean_p
    );

    let csv = "# AI training rack power trace\ntime_s,power_w\n0.0, 95000.0\n30.0, 118000.0\n60.0, 82000.0\n";
    let parsed = parse_workload_csv(csv).unwrap();
    assert_eq!(parsed.len(), 3);
    assert!((parsed[1].power_w - 118_000.0).abs() < 1e-9);
    // Exact trapezoidal average: (0.5*(95+118)*30 + 0.5*(118+82)*30) / 60 = 103.25 kW
    assert!((workload_mean_power_w(&parsed) - 103_250.0).abs() < 1e-6);

    // Reject non-monotonic timestamps
    assert!(parse_workload_csv("10, 1000\n5, 1000\n").is_err());
}

#[test]
fn ashrae_w_class_boundaries() {
    assert!(AshraeWClass::W1.contains_temp_c(15.0));
    assert!(!AshraeWClass::W1.contains_temp_c(25.0));
    assert!(AshraeWClass::W4.boundary().chillerless_at_30c_air);
    assert!(AshraeWClass::W4.boundary().heat_reuse_ready);
    assert!(AshraeWClass::WPlus.contains_temp_c(52.0));
    assert!(!AshraeWClass::WPlus.contains_temp_c(30.0));
}

#[test]
fn ai_pod_steady_hydraulic_energy_balance_and_kpis() {
    let spec = PodNetworkSpec::four_rack_480kw_pod();
    let sol = solve_pod_steady(&spec, spec.n_active_pumps);

    // Parallel manifold conservation: sum of branch flows == total flow, equal Δp across all 4 racks
    let sum_q: f64 = sol.racks.iter().map(|r| r.flow_lpm).sum();
    assert!((sum_q - sol.total_flow_lpm).abs() < 1e-9, "flow conservation: {sum_q} vs {}", sol.total_flow_lpm);
    for (branch, res) in spec.racks.iter().zip(&sol.racks) {
        let dp_check = branch.dp_pa(res.flow_lpm / 60_000.0);
        assert!(
            (dp_check - sol.manifold_dp_pa).abs() / sol.manifold_dp_pa.max(1.0) < 1e-6,
            "{}: branch Δp {dp_check:.1} Pa vs manifold {:.1} Pa",
            branch.name,
            sol.manifold_dp_pa
        );
    }
    // Lower hydraulic resistance rack (Rack1, 60 kPa) gets higher flow than highest resistance rack (Rack4, 70 kPa)
    assert!(
        sol.racks[0].flow_lpm > sol.racks[3].flow_lpm,
        "Rack1 flow ({:.1} L/min) should exceed Rack4 ({:.1} L/min)",
        sol.racks[0].flow_lpm,
        sol.racks[3].flow_lpm
    );

    // Exact liquid-loop energy balance closure
    assert!(
        sol.kpis.energy_balance_rel_err < 1e-10,
        "liquid energy balance error {:.3e} exceeded 1e-10",
        sol.kpis.energy_balance_rel_err
    );
    // First-law heat pump balance: Q_dh = Q_evap + P_hp
    let hp_err = (sol.kpis.heat_reuse_delivered_w - (sol.kpis.heat_reuse_evap_w + sol.kpis.heat_reuse_hp_elec_w)).abs();
    assert!(hp_err < 1e-6, "heat-reuse HP energy closure error {hp_err:.3e} W");

    // Loop first law recomputed from the solution: rho * cp * Q * (T_return - T_supply) = heat taken from the racks
    // plus the pump heat released into the coolant.
    let q_m3s = sol.total_flow_lpm / 60_000.0;
    let q_loop = spec.rho_coolant * spec.cp_coolant * q_m3s * (sol.t_return_k - sol.t_supply_k);
    let q_in = sol.kpis.total_liq_heat_w + sol.kpis.pump_heat_to_fluid_w;
    assert!((q_loop - q_in).abs() / q_in < 1e-9, "loop first law: rho cp Q dT = {q_loop:.3} W vs heat in {q_in:.3} W");

    // Definitions from the KPI fields: PUE = total facility power / IT power (cooling electrical power = pumps + dry
    // cooler fans + air cooling), heat-pump COP = delivered heat / electrical input, exergy rate of the district heat
    // = Q (1 - T0 / T_dh) (Carnot factor, dead state = ambient).
    let k = &sol.kpis;
    let p_cool = k.pump_elec_power_w + k.dry_cooler_fan_power_w + k.air_cooling_elec_power_w;
    let pue_def = (k.total_it_power_w + p_cool) / k.total_it_power_w;
    assert!((k.pue - pue_def).abs() < 1e-12, "PUE {:.9} vs (P_IT + P_cooling) / P_IT = {pue_def:.9}", k.pue);
    let cop_def = k.heat_reuse_delivered_w / k.heat_reuse_hp_elec_w;
    assert!(
        (k.heat_reuse_cop - cop_def).abs() / cop_def < 1e-9,
        "COP {:.6} vs Q_dh / P_hp = {cop_def:.6}",
        k.heat_reuse_cop
    );
    let t_dh = spec.plant.t_district_heat_k;
    let ex_def = k.heat_reuse_delivered_w * (1.0 - spec.plant.t_ambient_k / t_dh);
    assert!(
        (k.heat_reuse_exergy_w - ex_def).abs() / ex_def < 1e-9,
        "exergy rate of the district heat {:.3} W vs Q (1 - T0/T_dh) = {ex_def:.3} W",
        k.heat_reuse_exergy_w
    );
    // Second law: a heat pump that lifts the loop return heat (T_return) to T_dh cannot exceed the Carnot COP.
    assert!(sol.t_return_k < t_dh, "loop return {:.2} K must be below the district heat {t_dh:.2} K", sol.t_return_k);
    let cop_carnot = t_dh / (t_dh - sol.t_return_k);
    assert!(k.heat_reuse_cop <= cop_carnot, "COP {:.3} exceeds the Carnot limit {cop_carnot:.3}", k.heat_reuse_cop);
    // The pumps cannot deliver less hydraulic power than flow x head (all efficiencies are at most 1).
    let p_hyd = q_m3s * sol.pump_dp_pa;
    assert!(
        k.pump_elec_power_w >= p_hyd,
        "pump electrical power {:.1} W below the hydraulic power {p_hyd:.1} W",
        k.pump_elec_power_w
    );

    // PUE rebuilt from the specification alone (arithmetic, so round-off level): the pumps deliver the same flow at the
    // same speed, each at hydraulic efficiency max(eta_peak (2 x - x^2), 0.15) with x = q / q_bep (the pump curve of
    // the module documentation) and motor efficiency eta_motor; the dry cooler fans use fan_frac per watt of the loop
    // heat that is not reused; the residual air load (1 - alpha_liq) P_IT is removed at the air-cooling COP.
    let n_pumps = spec.n_active_pumps as f64;
    let q_pump = q_m3s / n_pumps;
    let x = (q_pump / (spec.pump.q_bep_lpm / 60_000.0)).clamp(0.0, 2.0);
    let eta_hyd = (spec.pump.eta_peak * (2.0 * x - x * x)).max(0.15);
    let p_pump_ref = n_pumps * q_pump * sol.pump_dp_pa / (eta_hyd * spec.pump.eta_motor);
    let p_it_ref: f64 = spec.racks.iter().map(|r| r.p_it_w).sum();
    let q_air_ref: f64 = spec.racks.iter().map(|r| (1.0 - r.alpha_liq) * r.p_it_w).sum();
    let p_fan_ref = spec.plant.dry_cooler_fan_frac * (1.0 - spec.plant.heat_reuse_frac) * q_loop;
    let p_air_ref = q_air_ref / spec.plant.air_cooling_cop;
    let pue_ref = 1.0 + (p_pump_ref + p_fan_ref + p_air_ref) / p_it_ref;
    crate::common::measure("pod_pue", k.pue, pue_ref);
    assert!(
        (k.pue - pue_ref).abs() / (pue_ref - 1.0) < 1e-10,
        "PUE {:.9} vs PUE rebuilt from the specification {pue_ref:.9} (pumps {p_pump_ref:.1} W, fans {p_fan_ref:.1} W, air {p_air_ref:.1} W)",
        k.pue
    );
    // ERE = (P_IT + P_cooling + P_hp - Q_dh) / P_IT (module documentation)
    let ere_def =
        (k.total_it_power_w + p_cool + k.heat_reuse_hp_elec_w - k.heat_reuse_delivered_w) / k.total_it_power_w;
    assert!((k.ere - ere_def).abs() < 1e-12, "ERE {:.9} vs its definition {ere_def:.9}", k.ere);
    crate::common::measure("pod_ere", k.ere, ere_def);
    crate::common::measure("pod_heat_reuse_cop", k.heat_reuse_cop, cop_carnot);
    // Second-law efficiency of the heat reuse: exergy of the district heat over the exergy put in (electrical input of
    // the heat pump plus the exergy of the loop heat at the return temperature, dead state = ambient).
    let ex_in = k.heat_reuse_hp_elec_w
        + k.heat_reuse_evap_w * (1.0 - spec.plant.t_ambient_k / sol.t_return_k.max(spec.plant.t_ambient_k));
    let ex_eff_def = k.heat_reuse_exergy_w / ex_in;
    crate::common::measure("pod_exergy_eff", k.heat_reuse_exergy_eff, ex_eff_def);
    assert!(
        (k.heat_reuse_exergy_eff - ex_eff_def).abs() < 1e-9,
        "exergy efficiency {:.9} vs exergy out / exergy in = {ex_eff_def:.9}",
        k.heat_reuse_exergy_eff
    );
    crate::common::measure("pod_junction_margin_k", k.min_junction_margin_k, 0.0);

    // Physical KPI sanity: PUE ~ 1.05-1.15 for warm-water W4 pod, ERE < PUE with 50% heat reuse, positive junction margin
    assert!(sol.kpis.pue > 1.0 && sol.kpis.pue < 1.25, "W4 pod PUE = {:.4}", sol.kpis.pue);
    assert!(
        sol.kpis.ere < sol.kpis.pue,
        "heat reuse should lower ERE ({:.3}) below PUE ({:.3})",
        sol.kpis.ere,
        sol.kpis.pue
    );
    assert!(sol.kpis.heat_reuse_cop > 2.5, "heat-reuse COP = {:.2}", sol.kpis.heat_reuse_cop);
    assert!(
        sol.kpis.heat_reuse_exergy_w > 0.0
            && sol.kpis.heat_reuse_exergy_eff > 0.0
            && sol.kpis.heat_reuse_exergy_eff < 1.0
    );
    assert!(
        sol.kpis.min_junction_margin_k > 0.0,
        "steady junction margin {:.2} K must stay positive",
        sol.kpis.min_junction_margin_k
    );
}

#[test]
fn cdu_redundant_pump_trip_failover_restores_flow_within_margin() {
    let spec = PodNetworkSpec::four_rack_480kw_pod();
    let normal = solve_pod_steady(&spec, 2);
    let degraded = solve_pod_steady(&spec, 1);

    // Losing 1 of 2 pumps drops total flow significantly
    assert!(
        degraded.total_flow_lpm < 0.85 * normal.total_flow_lpm,
        "1-pump flow ({:.1} L/min) should drop vs 2-pump ({:.1} L/min)",
        degraded.total_flow_lpm,
        normal.total_flow_lpm
    );

    // Transient failover: pump 0 trips at 30 s (5 s coast), standby detects at +3 s and ramps in 12 s
    let tr = simulate_cdu_pump_failover(&spec, 30.0, 5.0, 3.0, 12.0, 0.5, 120.0);
    assert!(
        tr.min_flow_lpm < 0.90 * normal.total_flow_lpm,
        "transient flow dip {:.1} L/min expected during failover",
        tr.min_flow_lpm
    );
    let end_flow = *tr.total_flow_lpm.last().unwrap();
    assert!(
        (end_flow - normal.total_flow_lpm).abs() / normal.total_flow_lpm < 1e-4,
        "standby pump should restore flow to {:.1} L/min, got {:.1} L/min",
        normal.total_flow_lpm,
        end_flow
    );
    assert!(
        tr.min_junction_margin_k > 0.0,
        "GPU junction margin ({:.2} K) must remain positive throughout N+1 failover",
        tr.min_junction_margin_k
    );
}
