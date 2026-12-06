//! Hot-gas inlet in a 3D duct with transported species and a passive temperature: a CFD Gas Inlet in the duct floor
//! injects 0.2 g/s of a CO2 / H2O / O2 / N2 mixture at 600 K (its own flow, gas interface open) into a cross-flow of air
//! (1 m/s, 20 °C). In the steady state the lattice must give back what the inlet put in, through the outlet face:
//!   mass flow of CO2 and H2O out of the box = ṁ · Y_k of the gas,
//!   heat flow out of the box = ṁ · (h(600 K) − h(T0)) of the gas (its sensible heat flow into the box).
//! The scalar transport uses the lattice's own link mass fluxes, so both balances close to the lattice's density
//! fluctuations (scratch-build checks of the helper: 3·10⁻⁵); 2 % covers the unsteady jet in the cross-flow (mean over the
//! last 0.4 s, ≈ 2 flow-through times). The mass fractions stay within 0 … 1 at the probe.
//! Skipped without the FluidX3D helper or an OpenCL device.

use crate::common::*;
use omp::geom::convert::box_face_interfaces;
use omp::library::Domain;

#[test]
fn inlet_species_and_heat_leave_the_duct() {
    if omp::cfd::helper::locate("omp-fluidx3d-3d").is_none() || omp::cfd::helper::devices().map(|d| d.is_empty()).unwrap_or(true) {
        eprintln!("skipped: no FluidX3D helper or no OpenCL device");
        return;
    }
    let mut b = B::new("Gas inlet balance", "");
    let dom = b.add(
        "cfd_domain",
        "Duct",
        0.0,
        200.0,
        &[
            ("dim", ch("3D (D3Q19)")),
            ("cells", i(60)),
            ("u_inf", f(FnSpec::Const { v: 1.0 })),
            ("bc_y", ch("No-slip walls")),
            ("bc_z", ch("No-slip walls")),
            ("T0", n(293.15)),
            ("passive_t", Value::Bool(true)),
            ("species", Value::Text("CO2, H2O".into())),
            ("frame_px", i(32)),
            ("vol_cells", i(2000)),
        ],
    );
    let mut dom_asset = box_asset("Duct", [0.0; 3], [0.2, 0.06, 0.06], [0.0; 3]);
    dom_asset.interfaces = box_face_interfaces(
        [0.0; 3],
        [0.2, 0.06, 0.06],
        ["face x0", "face x1", "face y0", "face y1", "face z0", "face z1"],
        Some(Domain::Fluid),
    );
    b.set_geom(dom, dom_asset);
    let inlet = b.add(
        "cfd_inlet",
        "Hot gas",
        0.0,
        0.0,
        &[
            ("flow", f(FnSpec::Const { v: 2e-4 })),
            ("T", f(FnSpec::Const { v: 600.0 })),
            ("x_in", Value::Text("CO2:0.1, H2O:0.1, O2:0.1, N2:0.7".into())),
        ],
    );
    b.set_geom(inlet, circle_asset("Hot gas opening", [-0.05, 0.0], 0.01));
    let probe = b.add("cfd_probe", "Outlet probe", 200.0, 200.0, &[("pos", v3(0.08, -0.01, 0.0))]);
    b.con(inlet, "domain", dom, "face y0");
    b.con(probe, "domain", dom, "objects");
    let mut p = b.p;
    p.study.kind = StudyKind::Transient;
    p.study.gravity = [0.0; 3];
    p.study.t_end = 1.2;
    p.study.dt = 0.005;
    p.study.out_dt = 0.02;
    let r = run(&p, 0);
    let mean = |comp: &str, name: &str| {
        let v = channel(&r, comp, name);
        let n0 = r.time.iter().position(|t| *t >= 0.8).unwrap();
        v[n0..].iter().sum::<f64>() / (v.len() - n0) as f64
    };
    let mdot = mean("Hot gas", "mass flow into the box");
    assert!(rel(mdot, 2e-4) < 1e-6, "inlet mass flow {mdot} kg/s");
    for sp in ["CO2", "H2O"] {
        let y = mean("Hot gas", &format!("Y_{sp} of the gas"));
        let out = mean("Duct", &format!("{sp} mass flow out of the box"));
        assert!(y > 0.05 && y < 0.2, "Y_{sp} of the gas {y}");
        assert!(rel(out, mdot * y) < 0.02, "{sp}: out of the box {out} kg/s vs injected {} kg/s", mdot * y);
        let yp = last(&r, "Outlet probe", &format!("Y_{sp}"));
        assert!((0.0..=y).contains(&yp), "Y_{sp} at the probe {yp} outside 0 … {y}");
    }
    let q_in = mean("Hot gas", "sensible heat flow into the box");
    let q_out = mean("Duct", "heat flow out of the box");
    // ṁ·c_p·ΔT ≈ 0.2 g/s × 1.1 kJ/(kg·K) × 307 K ≈ 68 W
    assert!((50.0..90.0).contains(&q_in), "sensible heat flow into the box {q_in} W");
    assert!(rel(q_out, q_in) < 0.02, "heat out of the box {q_out} W vs in {q_in} W");
    // the gas temperature is the given one; the air-equivalent temperature is above it (c_p of the mixture > c_p of air)
    assert!(rel(last(&r, "Hot gas", "gas temperature"), 600.0) < 0.01);
    assert!(last(&r, "Hot gas", "equivalent temperature") > 600.0);
}
