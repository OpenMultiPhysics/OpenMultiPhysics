//! HDF5 measurement files: datasets written with the in-repo writer come back as channels with units and timing
//! (waveform attributes and a sibling `time` dataset).

use omp::daq::read_daq_bytes;
use omp::hdf5::{AttrValue, DType, Hdf5Writer};

fn f64_bytes(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn hdf5_channels_with_units_and_time() {
    let mut w = Hdf5Writer::new_in_memory().unwrap();
    let y: Vec<f64> = (0..8).map(|k| 2.0 * k as f64).collect();
    w.write_dataset_contiguous(
        "/run1/force",
        DType::F64,
        &[8],
        &f64_bytes(&y),
        &[("unit", AttrValue::Str("N".into())), ("dt", AttrValue::F64(0.25)), ("t0", AttrValue::F64(1.0))],
    )
    .unwrap();
    // a second group with an explicit time dataset
    let t: Vec<f64> = vec![0.0, 0.1, 0.3, 0.6];
    w.write_dataset_contiguous("/run2/time", DType::F64, &[4], &f64_bytes(&t), &[("unit", AttrValue::Str("s".into()))])
        .unwrap();
    w.write_dataset_contiguous(
        "/run2/temp",
        DType::F64,
        &[4],
        &f64_bytes(&[20.0, 21.0, 23.0, 26.0]),
        &[("units", AttrValue::Str("degC".into()))],
    )
    .unwrap();
    let bytes = w.finish_bytes().unwrap();
    let d = read_daq_bytes("meas.h5", &bytes).expect("hdf5");
    let f = d.find("run1/force").expect("force");
    assert_eq!(f.values, y);
    assert_eq!(f.unit, "N");
    assert!((f.times()[7] - (1.0 + 7.0 * 0.25)).abs() < 1e-12);
    let temp = d.find("run2/temp").expect("temp");
    assert_eq!(temp.unit, "degC");
    assert_eq!(temp.times(), t);
}
