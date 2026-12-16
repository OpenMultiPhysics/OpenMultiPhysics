//! The EV fast-charger examples are specified within the ratings of their devices (1200 V / 150 A IGBT modules in the
//! front end, 1200 V / 360 A SiC MOSFET modules in the dual active bridge; peak currents 88-110 A and ≤ 280 A, blocking
//! voltage ≤ 1000 V, see the example description), so no run of either example lists a device beyond its rating:
//! `el_ev_charger` (400, 800 and 1000 V cases) and `el_ev_charger_step`. A binary built before the 360 A SiC module preset
//! was selected in the example reports "exceeds the rated current 120.0000 A" for the DAB bridges (seen with the 22:39 build).

use crate::common::*;

#[test]
fn ev_charger_examples_stay_within_the_device_ratings() {
    for id in ["el_ev_charger", "el_ev_charger_step"] {
        let p = demo_id(id);
        let cases = p.cases.cases.iter().enumerate().filter(|(_, c)| c.active).map(|(k, _)| k).collect::<Vec<_>>();
        assert!(!cases.is_empty());
        for k in cases {
            let r = run(&p, k);
            let notes: Vec<&str> =
                r.log.iter().flat_map(|l| l.lines()).filter(|l| l.contains("exceeds the rat")).collect();
            assert!(notes.is_empty(), "{id} case {k}: {notes:?}");
        }
    }
}
