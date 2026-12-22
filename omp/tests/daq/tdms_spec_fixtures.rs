//! TDMS reader against files that no code of this repository wrote.
//!
//! The fixtures in `fixtures/` were produced by `fixtures/gen_daq_tdms.py`, a short Python script that packs the
//! segments with `struct` from the public description of the NI TDMS file format (28 byte lead-in `TDSm` / ToC mask /
//! version 4713 / next-segment offset / raw-data offset; meta data with object paths, raw data index, properties and
//! data type codes; contiguous and interleaved raw data; per-segment endianness from the ToC). The expected values are
//! the raw values that the script packs, written down by hand here.
//!
//! * `daq_tdms_segments.tdms`: three segments. Segment 1 has meta data and data for five channels (f64, i16, u32, f32,
//!   i64, the last named `Ch'5`, written `'Ch''5'` in the path), segment 2 has data only and reuses segment 1's
//!   objects, segment 3 starts a new object list with channel 1 only, "same raw data index" (index length 0) and the
//!   next-segment offset `0xFFFF_FFFF_FFFF_FFFF` of a file that was not closed. Channel 1 has `wf_start_offset`,
//!   `wf_increment`, `unit_string` and a time stamp property.
//! * `daq_tdms_endian.tdms`: segment 1 big-endian interleaved (two f32 channels), segment 2 little-endian interleaved
//!   (two i16 channels with `wf_start_offset`), segment 3 big-endian contiguous (f64 `time`, f64 and i32 channels).
//! * `daq_tdms_daqmx.tdms`: DAQmx raw data with format-changing scalers (index marker `0x69120000`): an i16 channel at
//!   byte 0 and an i32 channel at byte 4 of an 8 byte stride, linear scales slope / intercept as properties.
//!
//! Tolerances: integer-valued samples and binary fractions are compared exactly; the DAQmx scale of the i16 channel
//! multiplies by 0.0003125, which is not a binary fraction, so it is compared to 1e-12 absolute (one product, one sum).

use omp::daq::{DaqChannel, DaqFile, DaqFormat, read_daq_bytes, tdms};

const SEGMENTS: &[u8] = include_bytes!("fixtures/daq_tdms_segments.tdms");
const ENDIAN: &[u8] = include_bytes!("fixtures/daq_tdms_endian.tdms");
const DAQMX: &[u8] = include_bytes!("fixtures/daq_tdms_daqmx.tdms");

fn same(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got, want, "{what}");
}

fn close(got: &[f64], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: {got:?} vs {want:?}");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol, "{what}[{k}]: got {g:e}, expected {w:e}");
    }
}

fn chan<'a>(d: &'a DaqFile, name: &str) -> &'a DaqChannel {
    d.find(name).unwrap_or_else(|| panic!("channel {name} missing in {:?}", d.channel_names()))
}

#[test]
fn tdms_three_segments_properties_and_data_types() {
    let d = read_daq_bytes("segments.tdms", SEGMENTS).expect("segments fixture");
    assert_eq!(d.format, DaqFormat::Tdms);
    assert!(d.warnings.is_empty(), "{:?}", d.warnings);
    // root object properties
    assert_eq!(d.props.get("name").map(String::as_str), Some("spec fixture"));
    assert_eq!(d.props.get("version").map(String::as_str), Some("2"));
    assert_eq!(d.groups.len(), 1);
    assert_eq!(d.groups[0].name, "Wave");
    assert_eq!(d.groups[0].props.get("description").map(String::as_str), Some("three segments"));
    assert_eq!(d.channel_names(), ["Wave/Ch1", "Wave/Ch2", "Wave/Ch3", "Wave/Ch4", "Wave/Ch'5"]);

    // f64, 2 values in each of the three segments; waveform timing -0.001 + 0.0005 k
    let c1 = chan(&d, "Wave/Ch1");
    assert_eq!(c1.unit, "V");
    same(&c1.values, &[0.5, -1.25, 2.0, 4.5, 8.0, -16.0], "Ch1 (f64, three segments)");
    assert_eq!((c1.t0, c1.dt), (-0.001, 0.0005));
    let want_t: Vec<f64> = (0..6).map(|k| -0.001 + 0.0005 * k as f64).collect();
    close(&c1.times(), &want_t, 1e-15, "Ch1 time base");
    // time stamp property: 2020-01-01T00:00:00.5Z is 3660681600.5 s after 1904-01-01 (fraction 2^63 / 2^64 = 0.5)
    assert_eq!(c1.props.get("wf_start_time").map(String::as_str), Some("3660681600.5"));

    // i16 with only wf_increment: start offset 0
    let c2 = chan(&d, "Wave/Ch2");
    assert_eq!(c2.unit, "counts");
    same(&c2.values, &[-3.0, 7.0, 300.0, -300.0], "Ch2 (i16)");
    assert_eq!((c2.t0, c2.dt), (0.0, 0.0005));
    close(&c2.times(), &[0.0, 0.0005, 0.001, 0.0015], 1e-15, "Ch2 time base");

    // u32 without any timing property: no time axis, the sample index is used
    let c3 = chan(&d, "Wave/Ch3");
    assert_eq!(c3.unit, "");
    same(&c3.values, &[4_000_000_000.0, 1.0, 0.0, 65536.0], "Ch3 (u32)");
    assert_eq!(c3.dt, 0.0);
    same(&c3.times(), &[0.0, 1.0, 2.0, 3.0], "Ch3 index axis");

    let c4 = chan(&d, "Wave/Ch4");
    assert_eq!(c4.unit, "m/s^2");
    same(&c4.values, &[0.25, -0.5, 1.5, 100.0], "Ch4 (f32)");

    // i64 beyond 32 bit, and a name with an escaped quote
    let c5 = chan(&d, "Wave/Ch'5");
    assert_eq!(c5.name, "Ch'5");
    same(&c5.values, &[-9_000_000_000.0, 9_000_000_000.0, 1.0, -1.0], "Ch'5 (i64)");
}

#[test]
fn tdms_endianness_is_per_segment_and_interleaved_layout_is_decoded() {
    let d = read_daq_bytes("endian.tdms", ENDIAN).expect("endian fixture");
    assert!(d.warnings.is_empty(), "{:?}", d.warnings);
    assert_eq!(d.channel_names(), ["BE/a", "BE/b", "LE/a", "LE/b", "BC/time", "BC/a", "BC/b"]);

    // segment 1: big-endian, interleaved f32 a0 b0 a1 b1 a2 b2
    let a = chan(&d, "BE/a");
    assert_eq!(a.unit, "K");
    same(&a.values, &[1.5, -2.5, 3.5], "BE/a");
    same(&a.times(), &[0.0, 0.25, 0.5], "BE/a time base");
    same(&chan(&d, "BE/b").values, &[100.0, 200.0, -300.0], "BE/b");

    // segment 2: little-endian, interleaved i16, start offset 5 s, increment 1 ms
    let a = chan(&d, "LE/a");
    same(&a.values, &[-1.0, 2.0, -3.0, 4.0], "LE/a");
    assert_eq!((a.t0, a.dt), (5.0, 1e-3));
    close(&a.times(), &[5.0, 5.001, 5.002, 5.003], 1e-12, "LE/a time base");
    same(&chan(&d, "LE/b").values, &[1000.0, -2000.0, 3000.0, -4000.0], "LE/b");

    // segment 3: big-endian contiguous, f64 time + f64 + i32; channels without waveform timing take the time channel
    assert_eq!(chan(&d, "BC/time").unit, "s");
    same(&chan(&d, "BC/time").values, &[0.0, 0.5, 1.5], "BC/time");
    let a = chan(&d, "BC/a");
    assert_eq!(a.unit, "bar");
    same(&a.values, &[0.1, 0.2, 0.30000000000000004], "BC/a");
    same(&a.times(), &[0.0, 0.5, 1.5], "BC/a time base");
    let b = chan(&d, "BC/b");
    same(&b.values, &[-7.0, 8.0, -9.0], "BC/b");
    same(&b.times(), &[0.0, 0.5, 1.5], "BC/b time base");
}

#[test]
fn tdms_daqmx_linear_scales() {
    let d = read_daq_bytes("daqmx.tdms", DAQMX).expect("daqmx fixture");
    assert_eq!(d.channel_names(), ["Dev1/ai0", "Dev1/ai1"]);
    let ai0 = chan(&d, "Dev1/ai0");
    assert_eq!(ai0.unit, "V");
    // raw i16 -32768, -1, 0, 32767 at byte 0 of an 8 byte stride: -1 + 0.0003125 x
    close(&ai0.values, &[-11.24, -1.0003125, -1.0, 9.2396875], 1e-12, "ai0");
    assert_eq!((ai0.t0, ai0.dt), (0.0, 1e-3));
    let ai1 = chan(&d, "Dev1/ai1");
    assert_eq!(ai1.unit, "N");
    // raw i32 -100000, 0, 1, 100000 at byte 4: 0.5 + 2 x
    same(&ai1.values, &[-199_999.5, 0.5, 2.5, 200_000.5], "ai1");
}

#[test]
fn tdms_daqmx_valid_file_reports_no_warnings() {
    // Two channels share one raw buffer of 4 records x 8 bytes. A correct reader finds that consistent.
    let d = read_daq_bytes("daqmx.tdms", DAQMX).expect("daqmx fixture");
    assert!(d.warnings.is_empty(), "a valid DAQmx file produced warnings: {:?}", d.warnings);
}

#[test]
fn tdms_truncated_and_malformed_files() {
    // wrong tag: not TDMS (the content sniffing would route it to the CSV reader, so call the reader directly)
    let mut bad = SEGMENTS.to_vec();
    bad[3] = b'x';
    let e = tdms::read_tdms("tag.tdms", &bad).expect_err("tag TDSx");
    assert!(e.contains("TDSm"), "{e}");
    // shorter than one lead-in
    let e = read_daq_bytes("short.tdms", &SEGMENTS[..20]).expect_err("20 bytes");
    assert!(!e.is_empty());
    // cut inside the meta data of segment 1 (lead-in 28 bytes + 32 bytes of meta data)
    let e = read_daq_bytes("cut_meta.tdms", &SEGMENTS[..60]).expect_err("cut inside the meta data");
    assert!(e.contains("truncated"), "{e}");
    // cut inside the raw data of segment 1: lenient read, the incomplete chunk is dropped and reported
    let d = read_daq_bytes("cut_raw.tdms", &SEGMENTS[..590]).expect("meta data complete");
    assert!(d.warnings.iter().any(|w| w.contains("truncated")), "{:?}", d.warnings);
    assert!(chan(&d, "Wave/Ch1").values.len() < 2, "an incomplete chunk must not yield samples");
}
