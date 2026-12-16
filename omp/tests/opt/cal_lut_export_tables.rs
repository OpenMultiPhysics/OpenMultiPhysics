//! Calibrated map export: fitted breakpoints become an E1 TableAsset, which reproduces the hidden map.
//! Hidden map (e.g. a loss coefficient over a normalized input): values at x = 0, 0.25, 0.5, 0.75, 1 under linear interpolation.

use omp::daq::{DaqChannel, DaqFile, DaqFormat, DaqGroup};
use omp::materials::{TableAxis, TableExtrap, TableInterp};
use omp::opt::calibrate::*;

const XS: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];
const TRUTH: [f64; 5] = [1.0, 2.5, 3.0, 2.0, 0.5];

fn interp(vals: &[f64], x: f64) -> f64 {
    let k = ((x / 0.25).floor() as usize).min(3);
    let f = (x - XS[k]) / 0.25;
    vals[k] * (1.0 - f) + vals[k + 1] * f
}

#[test]
fn fitted_breakpoints_export_as_a_lookup_table() {
    // "measured": the hidden map swept over x (time axis = x), small deterministic ripple
    let x: Vec<f64> = (0..=100).map(|k| k as f64 / 100.0).collect();
    let y: Vec<f64> = x.iter().enumerate().map(|(k, &xx)| interp(&TRUTH, xx) + 0.01 * (k as f64 * 1.7).sin()).collect();
    let mut data = DaqFile::new(DaqFormat::Csv, "sweep");
    data.groups.push(DaqGroup {
        name: "sweep".into(),
        channels: vec![DaqChannel::new("loss", "W", y).with_time(x.clone())],
        props: Default::default(),
    });

    let mut s = CalSetup::default();
    s.params = (0..5).map(|i| CalParam::new(&format!("loss_map[{i}]"), 0.0, 10.0).with_initial(5.0)).collect();
    s.channels = vec![CalChannel::new("loss", "Drive.loss")];
    s.method = CalMethod::LbfgsB;
    s.max_evals = 600;
    s.luts = vec![CalLut {
        name: "loss_map".into(),
        axes: vec![TableAxis { name: "x".into(), unit: "-".into(), coords: XS.to_vec() }],
        value_unit: "W".into(),
        interp: TableInterp::Linear,
        extrap: TableExtrap::Clamp,
    }];

    let xm = x.clone();
    let res = calibrate(
        &s,
        &data,
        &mut |p| Ok(ModelTrace { time: xm.clone(), channels: vec![xm.iter().map(|&xx| interp(p, xx)).collect()] }),
        None,
    )
    .expect("fit");
    let tables = export_luts(&s, &res).expect("export");
    assert_eq!(tables.len(), 1);
    let t = &tables[0];
    assert_eq!(t.name, "loss_map");
    assert_eq!(t.values.len(), 5);
    for (g, w) in t.values.iter().zip(TRUTH) {
        assert!((g - w).abs() < 0.05, "table {:?} vs truth {TRUTH:?}", t.values);
    }
    let mut p = omp::model::Project::default();
    install_tables(&mut p, tables);
    assert_eq!(p.tables.len(), 1);
}
