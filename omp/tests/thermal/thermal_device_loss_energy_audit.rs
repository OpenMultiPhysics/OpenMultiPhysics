//! Energy conservation across the electro-thermal coupling: the heat a switching power device hands to a
//! thermal network through its heat interface equals the loss energy it reports (conduction + E_on + E_off + E_rr).
//! Buck converter (MOSFET + Schottky diode, 100 kHz); both heat interfaces go through a 1 K/W conduction to a
//! fixed 300 K node, so the heat transferred by each conduction is the device's dissipated energy.

use crate::common::*;

#[test]
fn device_heat_equals_reported_loss() {
    let mut p = demo_id("el_buck");
    let mut b = B::new("x", "");
    std::mem::swap(&mut b.p, &mut p);
    let q = b.p.components.iter().find(|c| c.name == "Q1").unwrap().id;
    let d = b.p.components.iter().find(|c| c.name == "D1").unwrap().id;
    let amb = b.add("th_temperature", "Sink", 0.0, 600.0, &[("T", f(FnSpec::Const { v: 300.0 }))]);
    for (dev, name) in [(q, "RthQ"), (d, "RthD")] {
        let k = b.add("th_conduction", name, 0.0, 500.0, &[("r", n(1.0))]);
        b.con(dev, "heat", k, "a");
        b.con(k, "b", amb, "node");
    }
    let p = b.p;
    let r = run(&p, 0);
    for (dev, path) in [("Q1", "RthQ"), ("D1", "RthD")] {
        let e_dev: f64 = ["conduction energy", "turn-on energy", "turn-off energy", "recovery energy"]
            .iter()
            .map(|c| last(&r, dev, c))
            .sum();
        let e_heat = last(&r, path, "heat transferred");
        assert!(e_dev > 1e-5, "{dev}: loss energy {e_dev}");
        assert!(rel(e_heat, e_dev) < 1e-4, "{dev}: heat into the network {e_heat} J vs reported loss {e_dev} J");
    }
}
