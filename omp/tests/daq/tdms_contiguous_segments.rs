//! TDMS 2.0 reader on a byte buffer built per the specification: two segments (the second reuses the object list and
//! the raw data index), contiguous layout, waveform timing properties, units and file / group properties.

use crate::builders::*;
use omp::daq::read_daq_bytes;

#[test]
fn tdms_two_contiguous_segments() {
    let objs = vec![
        Obj { path: "/", index: Idx::None, props: vec![("name", Pv::Str("bench run"))] },
        Obj { path: "/'Dev'", index: Idx::None, props: vec![] },
        Obj {
            path: "/'Dev'/'V'",
            index: Idx::Num(10, 4),
            props: vec![
                ("unit_string", Pv::Str("V")),
                ("wf_start_offset", Pv::F64(0.0)),
                ("wf_increment", Pv::F64(0.5)),
            ],
        },
        Obj {
            path: "/'Dev'/'I'",
            index: Idx::Num(3, 4),
            props: vec![("unit_string", Pv::Str("A")), ("wf_increment", Pv::F64(0.5)), ("NumCh", Pv::I32(2))],
        },
    ];
    let mut raw1 = f64s(&[1.0, 2.0, 3.0, 4.0], false);
    raw1.extend(i32s(&[10, 20, 30, 40], false));
    let seg1 = tdms_segment(TOC_META | TOC_NEW_OBJ | TOC_RAW, &objs, &raw1);

    // second segment: no new object list, indices reused ("same as before")
    let objs2 = vec![
        Obj { path: "/'Dev'/'V'", index: Idx::Same, props: vec![] },
        Obj { path: "/'Dev'/'I'", index: Idx::Same, props: vec![] },
    ];
    let mut raw2 = f64s(&[5.0, 6.0, 7.0, 8.0], false);
    raw2.extend(i32s(&[50, 60, 70, 80], false));
    let seg2 = tdms_segment(TOC_META | TOC_RAW, &objs2, &raw2);

    // third segment: raw data only (no meta data at all), two more chunks
    let mut raw3 = f64s(&[9.0, 10.0, 11.0, 12.0], false);
    raw3.extend(i32s(&[90, 100, 110, 120], false));
    let seg3 = tdms_segment(TOC_RAW, &[], &raw3);

    let mut file = seg1;
    file.extend(seg2);
    file.extend(seg3);
    let d = read_daq_bytes("run.tdms", &file).expect("tdms");
    assert_eq!(d.format.label(), "NI TDMS");
    let v = d.find("Dev/V").expect("channel V");
    assert_eq!(v.values, (1..=12).map(|k| k as f64).collect::<Vec<_>>());
    assert_eq!(v.unit, "V");
    let t = v.times();
    assert!((t[11] - 5.5).abs() < 1e-12, "last time {}", t[11]);
    let i = d.find("I").expect("channel I by unique name");
    assert_eq!(i.values.len(), 12);
    assert_eq!(i.values[0], 10.0);
    assert_eq!(i.values[11], 120.0);
    assert_eq!(i.unit, "A");
    assert!(d.props.get("name").map(|s| s == "bench run").unwrap_or(false), "file property: {:?}", d.props);
}
