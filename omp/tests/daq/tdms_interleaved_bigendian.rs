//! TDMS reader: big-endian, interleaved layout with mixed data types and a sibling `Time` channel.

use crate::builders::*;
use omp::daq::read_daq_bytes;

#[test]
fn tdms_interleaved_big_endian_with_time_channel() {
    let objs = vec![
        Obj { path: "/'Scope'", index: Idx::None, props: vec![] },
        Obj { path: "/'Scope'/'Time'", index: Idx::Num(10, 3), props: vec![("unit_string", Pv::Str("s"))] },
        Obj { path: "/'Scope'/'A'", index: Idx::Num(9, 3), props: vec![("unit_string", Pv::Str("V"))] },
        Obj { path: "/'Scope'/'B'", index: Idx::Num(2, 3), props: vec![] },
    ];
    let (t, a, b) = ([0.0, 0.1, 0.2], [0.5f32, 1.5, 2.5], [-1i16, -2, -3]);
    let mut raw = Vec::new();
    for k in 0..3 {
        raw.extend(f64s(&[t[k]], true));
        raw.extend(f32s(&[a[k]], true));
        raw.extend(i16s(&[b[k]], true));
    }
    let toc = TOC_META | TOC_NEW_OBJ | TOC_RAW | TOC_INTERLEAVED | TOC_BIG_ENDIAN;
    let bytes = tdms_segment(toc, &objs, &raw);
    let d = read_daq_bytes("scope.tdms", &bytes).expect("tdms");
    let ca = d.find("Scope/A").unwrap();
    assert_eq!(ca.values, vec![0.5, 1.5, 2.5]);
    assert_eq!(ca.unit, "V");
    assert_eq!(ca.times(), vec![0.0, 0.1, 0.2], "time from the sibling Time channel");
    let cb = d.find("Scope/B").unwrap();
    assert_eq!(cb.values, vec![-1.0, -2.0, -3.0]);
    assert_eq!(cb.times(), vec![0.0, 0.1, 0.2]);
}
