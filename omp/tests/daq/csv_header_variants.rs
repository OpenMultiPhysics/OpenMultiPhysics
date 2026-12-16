//! Oscilloscope and generic CSV header variants (Tektronix, Keysight, Rigol DS1000Z / DS1000E, generic with units, decimal comma).

use omp::daq::read_daq_bytes;

fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{a:?} vs {b:?}");
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= 1e-9 * y.abs().max(1e-3), "{a:?} vs {b:?}");
    }
}

#[test]
fn csv_header_variants() {
    // Tektronix with a TIME column after the key,value meta lines
    let tek = "Model,MSO54\nRecord Length,3\nSample Interval,1.0E-6\nVertical Units,V\nTIME,CH1\n-1.0E-6,0.5\n0.0E0,0.6\n1.0E-6,0.7\n";
    let d = read_daq_bytes("tek.csv", tek.as_bytes()).unwrap();
    let c = d.find("CH1").expect("CH1");
    close(&c.values, &[0.5, 0.6, 0.7]);
    close(&c.times(), &[-1e-6, 0.0, 1e-6]);
    assert!(d.props.get("Model").map(|s| s == "MSO54").unwrap_or(false), "{:?}", d.props);

    // Tektronix without a time column: uniform axis from Sample Interval and Trigger Point
    let tek2 = "Model,DPO4054\nRecord Length,4\nSample Interval,2.000000E-06\nTrigger Point,2\nHorizontal Units,s\nVertical Units,V\nLabel,CH1\n0.1\n0.2\n0.3\n0.4\n";
    let d = read_daq_bytes("tek2.csv", tek2.as_bytes()).unwrap();
    let c = &d.groups[0].channels[0];
    close(&c.values, &[0.1, 0.2, 0.3, 0.4]);
    close(&c.times(), &[-4e-6, -2e-6, 0.0, 2e-6]);

    // Keysight InfiniiVision: x-axis row, units row
    let ks = "x-axis,1,2\nsecond,Volt,Volt\n-0.001,0.5,0.1\n0.0,0.6,0.2\n0.001,0.7,0.3\n";
    let d = read_daq_bytes("ks.csv", ks.as_bytes()).unwrap();
    let c2 = d.find("CH2").expect("numeric channel names become CHn");
    close(&c2.values, &[0.1, 0.2, 0.3]);
    close(&c2.times(), &[-1e-3, 0.0, 1e-3]);
    assert_eq!(c2.unit, "Volt");

    // Rigol DS1000Z: Start / Increment header, X is the sample index
    let rg =
        "X,CH1,Start,Increment\nSequence,Volt,-5.000000e-03,1.000000e-03\n0,0.10,,\n1,0.20,,\n2,0.30,,\n3,0.40,,\n";
    let d = read_daq_bytes("rigol.csv", rg.as_bytes()).unwrap();
    let c = d.find("CH1").expect("CH1");
    close(&c.values, &[0.1, 0.2, 0.3, 0.4]);
    close(&c.times(), &[-5e-3, -4e-3, -3e-3, -2e-3]);

    // Rigol DS1000E: Time(s),CH1(V)
    let re = "Time(s),CH1(V)\n0.000,1.0\n0.001,2.0\n0.002,3.0\n";
    let d = read_daq_bytes("rigol_e.csv", re.as_bytes()).unwrap();
    let c = d.find("CH1").unwrap();
    assert_eq!(c.unit, "V");
    close(&c.times(), &[0.0, 1e-3, 2e-3]);

    // generic: time in milliseconds, units in the names, '#' comment line
    let g = "# bench log\ntime (ms),Temp [degC],Power (W)\n0,20.0,5\n500,20.5,5\n1000,21.0,6\n";
    let d = read_daq_bytes("log.csv", g.as_bytes()).unwrap();
    let t = d.find("Temp").unwrap();
    assert_eq!(t.unit, "degC");
    close(&t.times(), &[0.0, 0.5, 1.0]);
    assert_eq!(d.find("Power").unwrap().unit, "W");

    // semicolon delimiter and decimal comma
    let sc = "time [s];value [V]\n0,0;1,5\n0,1;2,5\n0,2;3,5\n";
    let d = read_daq_bytes("de.csv", sc.as_bytes()).unwrap();
    let v = d.find("value").unwrap();
    close(&v.values, &[1.5, 2.5, 3.5]);
    close(&v.times(), &[0.0, 0.1, 0.2]);
}
