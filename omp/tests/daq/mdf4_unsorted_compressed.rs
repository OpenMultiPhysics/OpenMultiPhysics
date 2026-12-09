//! MDF4 reader: unsorted data group (1-byte record ids, two interleaved channel groups, table conversion with
//! interpolation) stored in a zlib-compressed DZ block, and a sorted group in a DZ block with byte transposition.

use crate::builders::*;
use omp::daq::read_daq_bytes;

#[test]
fn mdf4_unsorted_records_in_dz_block() {
    let mut m = Mf4::new();
    // group 1 (id 1): time f64 @1... record layout after the id byte: time f64 @0, value f64 @8 (16 bytes)
    let a_v = m.channel(0, "temp", "degC", 0, 0, 4, 8, 64);
    let a_t = m.channel(a_v, "t", "s", 0, 2, 4, 0, 64);
    let cg1 = m.group("slow", a_t, 1, 3, 16);
    // group 2 (id 2): time f64 @0, raw i16 @8 -> table conversion (raw 0 -> 0, raw 100 -> 10): 10 bytes
    let cc = m.conversion(4, &[0.0, 0.0, 100.0, 10.0], "bar");
    let b_v = m.channel(0, "pressure", "", cc, 0, 2, 8, 16);
    let b_t = m.channel(b_v, "t", "s", 0, 2, 4, 0, 64);
    let cg2 = m.group("fast", b_t, 2, 4, 10);
    m.link_groups(cg1, cg2);
    let mut data = Vec::new();
    let rec1 = |data: &mut Vec<u8>, t: f64, v: f64| {
        data.push(1);
        data.extend_from_slice(&t.to_le_bytes());
        data.extend_from_slice(&v.to_le_bytes());
    };
    let rec2 = |data: &mut Vec<u8>, t: f64, raw: i16| {
        data.push(2);
        data.extend_from_slice(&t.to_le_bytes());
        data.extend_from_slice(&raw.to_le_bytes());
    };
    rec2(&mut data, 0.0, 0);
    rec1(&mut data, 0.0, 20.0);
    rec2(&mut data, 0.1, 25);
    rec2(&mut data, 0.2, 50);
    rec1(&mut data, 0.3, 21.0);
    rec2(&mut data, 0.3, 100);
    rec1(&mut data, 0.6, 22.5);
    let dz = m.dz(&data, None);
    let dg = m.data_group(0, cg1, dz, 1);
    let bytes = m.finish(dg);
    let d = read_daq_bytes("unsorted.mf4", &bytes).expect("mf4");
    let temp = d.find("slow/temp").expect("temp");
    assert_eq!(temp.values, vec![20.0, 21.0, 22.5]);
    assert_eq!(temp.times(), vec![0.0, 0.3, 0.6]);
    assert_eq!(temp.unit, "degC");
    let p = d.find("fast/pressure").expect("pressure");
    assert_eq!(p.values.len(), 4);
    for (g, w) in p.values.iter().zip([0.0, 2.5, 5.0, 10.0]) {
        assert!((g - w).abs() < 1e-12, "{:?}", p.values);
    }
    assert_eq!(p.times(), vec![0.0, 0.1, 0.2, 0.3]);
}

#[test]
fn mdf4_sorted_dz_with_transposition() {
    let mut m = Mf4::new();
    let c_v = m.channel(0, "x", "m", 0, 0, 4, 8, 64);
    let c_t = m.channel(c_v, "time", "s", 0, 2, 4, 0, 64);
    let cg = m.group("g", c_t, 0, 6, 16);
    let mut rec = Vec::new();
    for k in 0..6 {
        rec.extend_from_slice(&(k as f64 * 0.01).to_le_bytes());
        rec.extend_from_slice(&((k * k) as f64).to_le_bytes());
    }
    let dz = m.dz(&rec, Some(16));
    let dg = m.data_group(0, cg, dz, 0);
    let d = read_daq_bytes("t.mf4", &m.finish(dg)).expect("mf4");
    let x = d.find("g/x").unwrap();
    assert_eq!(x.values, vec![0.0, 1.0, 4.0, 9.0, 16.0, 25.0]);
    assert!((x.times()[5] - 0.05).abs() < 1e-15);
}
