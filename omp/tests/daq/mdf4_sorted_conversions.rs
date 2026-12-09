//! MDF4 reader: sorted data group, master time channel, linear conversion, float channel with a unit text.

use crate::builders::*;
use omp::daq::read_daq_bytes;

#[test]
fn mdf4_sorted_group_with_linear_conversion() {
    let mut m = Mf4::new();
    // record: time f64 @0, raw u16 @8, f32 @10  (14 bytes)
    let cc = m.conversion(1, &[-5.0, 0.001], "V");
    let c_cur = m.channel(0, "current", "A", 0, 0, 4, 10, 32);
    let c_v = m.channel(c_cur, "voltage", "", cc, 0, 0, 8, 16);
    let c_t = m.channel(c_v, "time", "s", 0, 2, 4, 0, 64);
    let cg = m.group("Scope", c_t, 0, 5, 14);
    let mut rec = Vec::new();
    for k in 0..5u32 {
        rec.extend_from_slice(&(k as f64 * 0.25).to_le_bytes());
        rec.extend_from_slice(&((5000 + 100 * k) as u16).to_le_bytes());
        rec.extend_from_slice(&(k as f32 * 0.5 - 1.0).to_le_bytes());
    }
    let dt = m.dt(&rec);
    let dg = m.data_group(0, cg, dt, 0);
    let bytes = m.finish(dg);
    let d = read_daq_bytes("run.mf4", &bytes).expect("mf4");
    assert_eq!(d.format.label(), "ASAM MDF4");
    let v = d.find("Scope/voltage").expect("voltage");
    let want = [0.0, 0.1, 0.2, 0.3, 0.4];
    for (g, w) in v.values.iter().zip(want) {
        assert!((g - w).abs() < 1e-9, "{:?}", v.values);
    }
    assert_eq!(v.unit, "V", "unit from the conversion block");
    assert_eq!(v.times(), vec![0.0, 0.25, 0.5, 0.75, 1.0]);
    let i = d.find("Scope/current").unwrap();
    assert_eq!(i.values, vec![-1.0, -0.5, 0.0, 0.5, 1.0]);
    assert_eq!(i.unit, "A");
}
