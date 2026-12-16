//! Domain-owned attribute help overrides and component reference notes for the thermal domain
//! (`th_*`, excluding `th_point_kinetics` which belongs to `mhd`).

/// Per-attribute help overrides for the thermal domain (all help is inline on `ParamDef`).
pub fn specific_help(_kind: &str, _key: &str) -> Option<&'static str> {
    None
}

/// Component documentation notes for lumped thermal network components (`th_*`).
pub fn channel_notes(kind: &str) -> Option<&'static str> {
    if !super::net::is_thermal(kind) {
        return None;
    }
    Some(match kind {
        "th_pcm" | "th_pcm_slab" => {
            "Latent-heat storage (phase-change material, PCM) by the enthalpy method. The specific enthalpy is h(T, φ) = c_s·(T − T_sol) + (c_l − c_s)·φ·(T − T_sol) + L·φ [J/kg], zero at the solidus T_sol = T_m − ΔT/2, with c_s and c_l the specific heats of the solid and the liquid and L the latent heat of fusion. The liquid fraction φ rises smoothly (half cosine) over the melting range T_m ± ΔT/2, so the temperature rests on a plateau near T_m while the material charges or discharges. The step is backward Euler on the stored energy, m·Δh = ΣQ·Δt: the latent heat is resolved for any step length and energy is conserved.\n\n\
- Supercooling: with ΔT_sc > 0 freezing starts ΔT_sc below the melting range, and φ keeps its history (a partly molten material freezes only after the temperature has fallen onto the cooling branch). 'Initial liquid fraction' −1 starts in equilibrium at the initial temperature; a value in [0, 1] sets a supercooled liquid or an overheated solid.\n\
- Material: 'Material (id or name)' takes the melting range, latent heat, specific heats and conductivities from a phase-change Material of the project or the built-in library (for example paraffin_rt42); empty uses the attributes.\n\
- [[th_pcm|PCM Mass]]: a lumped mass on one node (interface 'node'). Channels: temperature (also in °C), liquid fraction, stored energy [J], latent energy stored [J].\n\
- [[th_pcm_slab|PCM Slab]]: a plate between the faces a and b, built of n cells (4 … 400) with conduction between them, k = (1 − φ)·k_s + φ·k_l, so a melting front (a Stefan problem) is resolved to one cell. The volume change of melting is neglected. Channels: mean temperature and the temperatures of both sides, heat flows a and b, liquid fraction, stored and latent energy.\n\
- Example: [[example:th_pcm_thermal_battery]]."
        }
        "th_delphi" => {
            "Compact thermal model of an IC package or power module that does not depend on the boundary conditions: the JEDEC JESD51-14 two-resistor model or the JEDEC DELPHI star-and-shunt network. The component expands into ordinary thermal-network nodes, conductances and a heat source, so it connects to everything that has a heat interface.\n\n\
- 2-Resistor (JEDEC): the junction node (heat capacity C_j, die power P_diss(t)) is joined to 'case' by R_jc and to 'board' by R_jb: C_j·dT_j/dt + (T_j − T_c)/R_jc + (T_j − T_b)/R_jb = P_diss. In steady state with fixed boundary temperatures T_j = (P_diss + T_c/R_jc + T_b/R_jb)/(1/R_jc + 1/R_jb).\n\
- DELPHI (Star + Shunt): seven interfaces (junction, top_inner, top_outer, bot_inner, bot_outer, sides, leads). Six star resistances R_j,k run from the junction to the surfaces; five optional shunt resistances join neighbouring surfaces (0 leaves a shunt open).\n\
- Wire the case / board or the surface interfaces to the heat nodes or surfaces they touch. The junction interface cannot attach directly to an FE surface. An unwired surface is insulated, and the model check warns when none is wired. P_diss adds to any other heat source on the junction.\n\
- Example: [[example:th_delphi_datacenter_rack]]."
        }
        _ => super::net::notes(kind),
    })
}
