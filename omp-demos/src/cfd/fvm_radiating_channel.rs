use crate::prelude::*;

/// Hot gas cooled in a channel with cold walls, with and without gray discrete-ordinates radiation:
/// two `fvm_flow_2d` components with the same mesh, flow and walls.
///
/// Hand estimates: laminar flow (Re_Dh = ρ u D_h / μ = 1 200, Pr = 0.67), so the convective thermal
/// entry length 0.05 Re Pr D_h ≈ 8 m is much longer than the 1 m channel and the core stays near
/// 1 500 K without radiation. With κ = 1 /m the gas is optically thin across the channel (κ H = 0.1);
/// its emission 4 κ σ (T⁴ − T_w⁴) ≈ 1.1 MW/m³ at the inlet cools the centre line (u_c = 1.5 u) at
/// q''' / (ρ c_p u_c) ≈ 2 000 K/m; integrating dT/dx = −4 κ σ (T⁴ − T_w⁴) / (ρ c_p u_c) gives about 900 K
/// at the probe (x = 0.9 m), an optically thin bound that self-absorption raises somewhat.
pub fn build() -> Project {
    let mut bld = B::new(
        "Radiating hot gas in a channel - discrete-ordinates radiation versus convection only",
        "Gas at 1500 K enters a 1 m long, 0.1 m high channel at 1 m/s between walls held at 500 K (emissivity 0.8), solved twice on the same \
2 000-cell mesh: once with the energy equation alone and once with gray discrete-ordinates radiation (S6, absorption coefficient 1 /m). \
Hand check: the flow is laminar (Re_Dh = 1200, Pr = 0.67) and its thermal entry length 0.05 Re Pr D_h is about 8 m, so without radiation \
the core stays near 1500 K ('T probe' at x = 0.9 m on the centre line). The gas is optically thin across the channel (kappa H = 0.1); its \
emission 4 kappa sigma (T^4 - T_w^4) = 1.1 MW/m3 at the inlet cools it at about 2000 K/m on the centre line (u_c = 1.5 m/s); integrating \
dT/dx = -4 kappa sigma (T^4 - T_w^4) / (rho c_p u_c) gives about 900 K at the probe (optically thin estimate; self-absorption keeps the \
computed value somewhat higher), and the 'total wall heat flow (conduction + radiation)' is larger than the convective wall heat flow \
without radiation. The 'radiation power balance \
error' (net emission of the medium minus the net flux into the boundaries) is zero to the radiation solver tolerance. Fields: temperature, \
incident radiation G and the radiative source. The CFD Gas Inlet mass flow rho u H = 0.03 kg/s per metre of depth sets the mean inlet speed 1 m/s and its temperature the inlet temperature 1500 K; the Fluid Domain supplies c_p, k and T0.",
    );
    let params = |radiation: &str| -> Vec<(&'static str, Value)> {
        vec![
            ("shape", ch("Channel")),
            ("length", n(1.0)),
            ("height", n(0.1)),
            ("nx", i(100)),
            ("ny", i(20)),
            ("rho", n(0.3)),
            ("mu", n(5e-5)),
            ("cp", n(1200.0)),
            ("k_th", n(0.09)),
            ("energy", b(true)),
            ("radiation", ch(radiation)),
            ("rad_quad", ch("S6")),
            ("rad_kappa", n(1.0)),
            ("rad_sigma_s", n(0.0)),
            ("rad_interval", i(10)),
            ("u_in", n(1.0)),
            ("profile", ch("Parabolic (laminar, fully developed)")),
            ("p_out", n(0.0)),
            ("t_in", n(1500.0)),
            ("wall_thermal", ch("Fixed temperature")),
            ("rad_eps", n(0.8)),
            ("max_iter", i(3000)),
            ("tol", n(1e-6)),
            ("probe", v3(0.9, 0.05, 0.0)),
            ("profile_x", n(0.5)),
        ]
    };
    let dom = bld.add(
        "cfd_domain",
        "ChannelDomain",
        240.0,
        180.0,
        &[
            ("dim", ch("2D (D2Q9, x–y plane)")),
            ("fluid", ch("Custom")),
            ("rho", n(0.3)),
            ("nu", n(5e-5 / 0.3)),
            ("cp", n(1200.0)),
            ("k", n(0.09)),
            ("thermal", yes()),
            ("T0", n(1500.0)),
            ("u_inf", f(FnSpec::Const { v: 1.0 })),
            ("bc_x", ch("Far field (free stream)")),
            ("bc_y", ch("No-slip walls")),
        ],
    );
    bld.set_geom(dom, rect_asset("ChannelDomain", [0.5, 0.05], [1.0, 0.1], 0.0));
    let inlet = bld.add(
        "cfd_inlet",
        "HotGasInlet",
        80.0,
        180.0,
        &[
            ("mode", ch("Gas jet")),
            ("flow", f(FnSpec::Const { v: 0.3 * 1.0 * 0.1 })),
            ("T", f(FnSpec::Const { v: 1500.0 })),
        ],
    );
    let walls = bld.add(
        "th_temperature",
        "ColdWalls",
        240.0,
        340.0,
        &[("T", f(FnSpec::Const { v: 500.0 }))],
    );
    let conv = bld.add("fvm_flow_2d", "Convection only", 480.0, 120.0, &params("None"));
    let rad = bld.add("fvm_flow_2d", "With radiation", 480.0, 280.0, &params("Discrete ordinates (gray)"));
    bld.con(inlet, "domain", dom, "objects");
    bld.con(conv, "fluid", dom, "objects");
    bld.con(rad, "fluid", dom, "objects");
    bld.con(walls, "node", conv, "thermal");
    bld.con(walls, "node", rad, "thermal");
    bld.note(280.0, 40.0, "Same channel and walls; compare 'T probe' and the wall heat flows of the two runs.");
    let s = &mut bld.p.study;
    s.kind = StudyKind::Static;
    s.gravity = [0.0, 0.0, 0.0];
    bld.p
}
