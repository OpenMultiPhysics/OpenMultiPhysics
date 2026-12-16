//! TDMS reader: DAQmx raw data with format-changing scalers (i16 raw values) and the linear `NI_Scale` properties.

use crate::builders::*;
use omp::daq::read_daq_bytes;

#[test]
fn tdms_daqmx_linear_scaling() {
    // two channels share a 4 byte stride: ch0 at byte 0, ch1 at byte 2 (i16 each), 3 records
    let objs = vec![
        Obj { path: "/'Task'", index: Idx::None, props: vec![] },
        Obj {
            path: "/'Task'/'ch0'",
            index: Idx::Daqmx(3, 3, 0, 4),
            props: vec![
                ("NI_Scale[0]_Linear_Slope", Pv::F64(0.01)),
                ("NI_Scale[0]_Linear_Y_Intercept", Pv::F64(-1.0)),
                ("unit_string", Pv::Str("V")),
                ("wf_increment", Pv::F64(1e-3)),
            ],
        },
        Obj {
            path: "/'Task'/'ch1'",
            index: Idx::Daqmx(3, 3, 2, 4),
            props: vec![
                ("NI_Scale[0]_Linear_Slope", Pv::F64(0.02)),
                ("NI_Scale[0]_Linear_Y_Intercept", Pv::F64(0.0)),
                ("wf_increment", Pv::F64(1e-3)),
            ],
        },
    ];
    let raw = i16s(&[100, 10, 200, 20, 300, -30], false);
    let bytes = tdms_segment(TOC_META | TOC_NEW_OBJ | TOC_RAW | TOC_DAQMX, &objs, &raw);
    let d = read_daq_bytes("daqmx.tdms", &bytes).expect("tdms");
    let c0 = d.find("Task/ch0").unwrap();
    let want0 = [0.0, 1.0, 2.0];
    for (g, w) in c0.values.iter().zip(want0) {
        assert!((g - w).abs() < 1e-12, "{:?}", c0.values);
    }
    let c1 = d.find("Task/ch1").unwrap();
    let want1 = [0.2, 0.4, -0.6];
    assert_eq!(c1.values.len(), 3);
    for (g, w) in c1.values.iter().zip(want1) {
        assert!((g - w).abs() < 1e-12, "{:?}", c1.values);
    }
    assert!((c0.times()[2] - 2e-3).abs() < 1e-15);
}
