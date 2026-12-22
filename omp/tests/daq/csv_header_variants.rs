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


// Merged from daq/csv_dialect_fixtures.rs
mod merged_csv_dialect_fixtures {
    // CSV reader against hand-written files in the dialects that spreadsheet exports, loggers and oscilloscopes produce.
    // Every file below is written out literally in this test from the usual conventions of the dialect (RFC 4180 style
    // comma files with CRLF line ends and quoted fields, a byte order mark in front of the header as exported by
    // spreadsheet programs, semicolon separated files with a decimal comma as written under German or French locale
    // settings, tab separated files with a units row, whitespace separated numbers). The expected channel names, units,
    // sample counts, time bases and values are the numbers typed into the files; the reader must reproduce them exactly
    // (decimal strings parse to the same f64 as the Rust literal, time unit factors are exact powers of ten, so the unit
    // scaled time bases are compared to 1e-15 relative).

    use omp::daq::{DaqChannel, DaqFile, DaqFormat, csv, read_daq_bytes};

    fn chan<'a>(d: &'a DaqFile, name: &str) -> &'a DaqChannel {
        d.find(name).unwrap_or_else(|| panic!("channel {name} missing in {:?}", d.channel_names()))
    }

    fn close(got: &[f64], want: &[f64], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: {got:?} vs {want:?}");
        for (k, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= 1e-15 * w.abs().max(1e-12), "{what}[{k}]: got {g:e}, expected {w:e}");
        }
    }

    #[test]
    fn csv_rfc4180_crlf_bom_quoted_names_with_units() {
        let text = "\u{feff}\"Time (s)\",\"Voltage (V)\",\"Current (A)\"\r\n0.0,1.5,0.25\r\n0.001,2.5,0.5\r\n0.002,3.5,0.75\r\n";
        let d = read_daq_bytes("export.csv", text.as_bytes()).expect("csv");
        assert_eq!(d.format, DaqFormat::Csv);
        let v = chan(&d, "Voltage");
        assert_eq!((v.unit.as_str(), v.len()), ("V", 3));
        assert_eq!(v.values, [1.5, 2.5, 3.5]);
        close(&v.times(), &[0.0, 0.001, 0.002], "Voltage time base");
        let i = chan(&d, "Current");
        assert_eq!((i.unit.as_str(), i.len()), ("A", 3));
        assert_eq!(i.values, [0.25, 0.5, 0.75]);
        // no BOM residue in the time channel name, and the time axis is itself reachable
        let t = chan(&d, "Time");
        assert_eq!(t.unit, "s");
        assert_eq!(t.values, [0.0, 0.001, 0.002]);
    }

    #[test]
    fn csv_semicolon_decimal_comma_quoted_names() {
        let text = "\"Zeit [s]\";\"Drehzahl [1/min]\";\"Moment [Nm]\"\n0,0;1500,5;-2,25\n0,5;1600,25;-2,5\n1,0;1700,75;-2,75\n";
        let d = read_daq_bytes("de.csv", text.as_bytes()).expect("csv");
        let n = chan(&d, "Drehzahl");
        assert_eq!(n.unit, "1/min");
        assert_eq!(n.values, [1500.5, 1600.25, 1700.75]);
        close(&n.times(), &[0.0, 0.5, 1.0], "Drehzahl time base");
        let m = chan(&d, "Moment");
        assert_eq!(m.unit, "Nm");
        assert_eq!(m.values, [-2.25, -2.5, -2.75]);
        assert_eq!(chan(&d, "Zeit").values, [0.0, 0.5, 1.0]);
    }

    #[test]
    fn csv_tab_separated_with_units_row() {
        let text = "Time\tTemp\tPressure\ns\tdegC\tbar\n0\t20.5\t1.01\n1\t21.5\t1.02\n2\t22\t1.03\n";
        let d = read_daq_bytes("log.tsv", text.as_bytes()).expect("csv");
        let t = chan(&d, "Temp");
        assert_eq!(t.unit, "degC");
        assert_eq!(t.values, [20.5, 21.5, 22.0]);
        close(&t.times(), &[0.0, 1.0, 2.0], "Temp time base");
        let p = chan(&d, "Pressure");
        assert_eq!(p.unit, "bar");
        assert_eq!(p.values, [1.01, 1.02, 1.03]);
    }

    #[test]
    fn csv_time_column_units_are_converted_to_seconds() {
        // microseconds, scientific notation with explicit signs
        let us = "time (us),V\n0,+1.0E+00\n250,2.5E-01\n500,-3.0e-1\n";
        let d = read_daq_bytes("us.csv", us.as_bytes()).expect("csv");
        let v = chan(&d, "V");
        assert_eq!(v.values, [1.0, 0.25, -0.3]);
        close(&v.times(), &[0.0, 250e-6, 500e-6], "us time base");
        // milliseconds in a Keysight style header with channel names and units in parentheses
        let ms = "Time (ms),Channel 1 (V),Channel 2 (V)\n-1.5,0.1,0.2\n0.0,0.3,0.4\n1.5,0.5,0.6\n";
        let d = read_daq_bytes("ms.csv", ms.as_bytes()).expect("csv");
        let c2 = chan(&d, "Channel 2");
        assert_eq!(c2.unit, "V");
        assert_eq!(c2.values, [0.2, 0.4, 0.6]);
        close(&c2.times(), &[-1.5e-3, 0.0, 1.5e-3], "ms time base");
        assert_eq!(chan(&d, "Channel 1").values, [0.1, 0.3, 0.5]);
    }

    #[test]
    fn csv_whitespace_separated_numbers_with_comments_and_blank_lines() {
        let text = "# bench log, 3 columns\n\n0.0 1.0 10.0\n% second comment style\n0.1 2.0 20.0\n// third style\n0.2 3.0 30.0\n";
        let d = read_daq_bytes("plain.txt", text.as_bytes()).expect("csv");
        // no header: the rising first column is the time axis, the others are named col2, col3
        let c2 = chan(&d, "col2");
        assert_eq!(c2.values, [1.0, 2.0, 3.0]);
        close(&c2.times(), &[0.0, 0.1, 0.2], "col2 time base");
        assert_eq!(chan(&d, "col3").values, [10.0, 20.0, 30.0]);
    }

    #[test]
    fn csv_quoted_field_may_contain_the_delimiter() {
        // RFC 4180: a comma inside a quoted field belongs to the field, so this header has two columns
        let text = "\"Time (s)\",\"Pressure, absolute (bar)\"\n0.0,1.0\n1.0,1.5\n2.0,2.0\n";
        let d = read_daq_bytes("quoted.csv", text.as_bytes()).expect("csv");
        assert_eq!(d.groups[0].channels.len(), 2, "channels: {:?}", d.channel_names());
        let p = chan(&d, "Pressure, absolute");
        assert_eq!(p.unit, "bar");
        assert_eq!(p.values, [1.0, 1.5, 2.0]);
    }

    #[test]
    fn csv_unreadable_files_are_rejected() {
        assert!(csv::read_csv("empty.csv", b"").is_err());
        assert!(csv::read_csv("blank.csv", b"\n\n# only a comment\n").is_err());
        // header without data rows
        let e = csv::read_csv("head.csv", b"time,value\n").expect_err("header only");
        assert!(e.contains("no numeric data"), "{e}");
        // text only
        assert!(csv::read_csv("text.csv", b"hello world\nthis is not data\n").is_err());
        // calendar time stamps are not numbers: rejected instead of read as wrong numbers
        let iso = "time,value\n2024-01-01T00:00:00,1.0\n2024-01-01T00:00:01,2.0\n";
        assert!(csv::read_csv("iso.csv", iso.as_bytes()).is_err());
        // binary garbage that is neither a known container nor text
        assert!(read_daq_bytes("garbage.bin", &[0u8, 159, 146, 150, 0, 0, 255, 254]).is_err());
    }
}
