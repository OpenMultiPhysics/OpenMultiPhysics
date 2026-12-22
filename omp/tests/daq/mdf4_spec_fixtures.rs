//! MDF 4 reader against files that no code of this repository wrote.
//!
//! The three fixtures in `fixtures/` were produced by `fixtures/gen_daq_mdf4.py`, a short Python script that packs the
//! blocks with `struct` and `zlib` from the public ASAM MDF 4 block layout (identification block, `##HD`, `##FH`, `##DG`,
//! `##CG`, `##CN`, `##CC`, `##TX`, `##DT`, `##DZ`, `##DL`, `##HL`; 24 byte block header, link list, data part). The
//! expected arrays below are written down from the raw values that the script packs, by hand, not read back from the
//! reader.
//!
//! * `daq_mdf4_sorted.mf4`: one sorted data group, 6 records of 27 data bytes plus 1 invalidation byte, 8 channels:
//!   master time (f64 LE), `speed` (u16 LE, linear conversion `-40 + 0.0625 x`, unit only in the conversion block),
//!   `torque` (i16 BE, linear `12.5 - 0.125 x`, invalidation bit set for record 3), `temp` (f32 LE), `press` (f64 BE),
//!   `flags` (4 bit unsigned field at bit offset 2 with other bits set), `rat` (u8, rational conversion `x^2/(x+1)`) and
//!   `tab` (u8, table conversion with interpolation, keys 0, 10, 20 -> 0, 100, 150, clamped outside).
//! * `daq_mdf4_unsorted.mf4`: unsorted data group with 1 byte record ids, two channel groups of different record
//!   length interleaved in the order F F S F F S F (u32 LE counter; f32 BE and u16 BE values).
//! * `daq_mdf4_dz_hl.mf4`: sorted group whose data is a header list -> data list -> two zlib `DZ` blocks with byte
//!   transposition (record size 16), i32 LE channel with linear conversion `1 + 2 x` and an f32 LE channel.
//!
//! All raw values were chosen so that the converted values are exact binary fractions (checked with `==`), except the
//! rational conversion (1e-15 relative: one division) and the f32 channel `temp` (compared with the f32 value widened
//! to f64, which is what an f32 sample is).

use omp::daq::{DaqChannel, DaqFile, DaqFormat, mdf4, read_daq_bytes};

const SORTED: &[u8] = include_bytes!("fixtures/daq_mdf4_sorted.mf4");
const UNSORTED: &[u8] = include_bytes!("fixtures/daq_mdf4_unsorted.mf4");
const DZ_HL: &[u8] = include_bytes!("fixtures/daq_mdf4_dz_hl.mf4");

/// Exact comparison where NaN equals NaN.
fn same(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: {got:?} vs {want:?}");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        let eq = (g.is_nan() && w.is_nan()) || g == w;
        assert!(eq, "{what}[{k}]: got {g:e}, expected {w:e} (all: {got:?})");
    }
}

fn chan<'a>(d: &'a DaqFile, name: &str) -> &'a DaqChannel {
    d.find(name).unwrap_or_else(|| panic!("channel {name} missing in {:?}", d.channel_names()))
}

#[test]
fn mdf4_sorted_group_channels_units_and_values() {
    let d = read_daq_bytes("sorted.mf4", SORTED).expect("sorted fixture");
    assert_eq!(d.format, DaqFormat::Mdf4);
    assert_eq!(d.props.get("mdf_version").map(String::as_str), Some("4.10"));
    assert_eq!(d.props.get("start_time_ns").map(String::as_str), Some("1700000000000000000"));
    assert!(d.warnings.is_empty(), "{:?}", d.warnings);
    assert_eq!(d.groups.len(), 1);
    assert_eq!(d.groups[0].name, "Engine");
    assert_eq!(
        d.channel_names(),
        ["Engine/time", "Engine/speed", "Engine/torque", "Engine/temp", "Engine/press", "Engine/flags", "Engine/rat", "Engine/tab"]
    );

    let time = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0];
    let units = [("time", "s"), ("speed", "rpm"), ("torque", "Nm"), ("temp", "degC"), ("press", "kPa"), ("flags", ""), ("rat", ""), ("tab", "")];
    for (name, unit) in units {
        let c = chan(&d, name);
        assert_eq!(c.unit, unit, "unit of {name}");
        assert_eq!(c.len(), 6, "samples of {name}");
        // time base: the master channel of the group, the same 6 stamps for every channel
        same(&c.times(), &time, &format!("time base of {name}"));
    }
    same(&chan(&d, "time").values, &time, "time");
    // u16 LE through linear -40 + 0.0625 x
    same(&chan(&d, "speed").values, &[-40.0, 22.5, 85.0, 2460.0, 4055.9375, 731.5625], "speed");
    // i16 BE through linear 12.5 - 0.125 x; record 3 is flagged invalid
    same(&chan(&d, "torque").values, &[37.5, 12.625, 12.5, f64::NAN, -4083.375, 4108.5], "torque");
    same(&chan(&d, "temp").values, &[-1.5, 0.0, 21.75, 100.125, 1000.0, -273.15_f32 as f64], "temp");
    same(&chan(&d, "press").values, &[101.325, 0.0, -0.001, 250000.5, 1e-9, 3.0], "press");
    same(&chan(&d, "flags").values, &[0.0, 3.0, 7.0, 15.0, 8.0, 1.0], "flags");
    same(&chan(&d, "tab").values, &[0.0, 50.0, 100.0, 125.0, 150.0, 150.0], "tab");
    // rational conversion x^2 / (x + 1) of raw 0..5
    let rat = &chan(&d, "rat").values;
    let want = [0.0, 0.5, 4.0 / 3.0, 2.25, 3.2, 25.0 / 6.0];
    assert_eq!(rat.len(), 6);
    for (g, w) in rat.iter().zip(want) {
        assert!((g - w).abs() <= 1e-15 * w.abs().max(1.0), "rat: {rat:?} vs {want:?}");
    }
}

#[test]
fn mdf4_unsorted_interleaved_groups_with_record_ids() {
    let d = read_daq_bytes("unsorted.mf4", UNSORTED).expect("unsorted fixture");
    assert_eq!(d.format, DaqFormat::Mdf4);
    assert!(d.warnings.is_empty(), "{:?}", d.warnings);
    assert_eq!(d.channel_names(), ["Fast/time", "Fast/counter", "Slow/time", "Slow/vib", "Slow/code"]);

    let fast_t = [0.0, 0.01, 0.02, 0.03, 0.04];
    let counter = chan(&d, "Fast/counter");
    assert_eq!(counter.unit, "");
    same(&counter.values, &[4_000_000_000.0, 1.0, 0.0, 123_456_789.0, 4_294_967_295.0], "counter (u32 LE)");
    same(&counter.times(), &fast_t, "Fast time base");
    same(&chan(&d, "Fast/time").values, &fast_t, "Fast/time");

    let slow_t = [0.0, 0.025];
    let vib = chan(&d, "Slow/vib");
    assert_eq!(vib.unit, "g");
    same(&vib.values, &[-0.5, 9.8125], "vib (f32 BE)");
    same(&vib.times(), &slow_t, "Slow time base");
    same(&chan(&d, "Slow/code").values, &[258.0, 65534.0], "code (u16 BE)");
    same(&chan(&d, "Slow/time").values, &slow_t, "Slow/time");
}

#[test]
fn mdf4_header_list_data_list_compressed_transposed_blocks() {
    let d = read_daq_bytes("dz.mf4", DZ_HL).expect("dz fixture");
    assert!(d.warnings.is_empty(), "{:?}", d.warnings);
    assert_eq!(d.channel_names(), ["Cmp/time", "Cmp/cnt", "Cmp/x"]);
    let time = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5];
    let cnt = chan(&d, "cnt");
    assert_eq!(cnt.unit, "ticks");
    // raw i32 LE -2e9, -1, 0, 1, 7, 2e9 through 1 + 2 x
    same(&cnt.values, &[-3_999_999_999.0, -1.0, 1.0, 3.0, 15.0, 4_000_000_001.0], "cnt");
    same(&cnt.times(), &time, "time base");
    let x = chan(&d, "x");
    assert_eq!(x.unit, "m");
    same(&x.values, &[0.125, -8.5, 1024.0, 3.5, -0.0625, 6.0], "x (f32 LE)");
}

#[test]
fn mdf4_malformed_files_are_rejected() {
    // truncated inside the header block (offset 100 of a 104 byte block that starts at 64)
    let e = read_daq_bytes("trunc_hd.mf4", &SORTED[..100]).expect_err("cut inside ##HD");
    assert!(e.contains("MDF4"), "{e}");
    // truncated inside the last block of the file
    let e = read_daq_bytes("trunc_tail.mf4", &SORTED[..SORTED.len() - 8]).expect_err("cut inside the last block");
    assert!(e.contains("MDF4") && e.contains("invalid length"), "{e}");
    // shorter than the identification block plus a block header
    assert!(read_daq_bytes("tiny.mf4", &SORTED[..60]).is_err());

    // wrong magic (the content sniffing of read_daq_bytes would route it to the CSV reader, so call the reader)
    let mut bad = SORTED.to_vec();
    bad[..8].copy_from_slice(b"XDF     ");
    let e = mdf4::read_mdf4("magic.mf4", &bad).expect_err("wrong magic");
    assert!(e.contains("not an MDF file"), "{e}");

    // MDF 3 identification: version text 3.30
    let mut v3 = SORTED.to_vec();
    v3[8..16].copy_from_slice(b"3.30    ");
    let e = read_daq_bytes("v3.mf4", &v3).expect_err("MDF 3");
    assert!(e.contains("3.30") && e.contains("not supported"), "{e}");

    // header block id destroyed
    let mut nohd = SORTED.to_vec();
    nohd[64..68].copy_from_slice(b"##XX");
    let e = read_daq_bytes("nohd.mf4", &nohd).expect_err("no ##HD");
    assert!(e.contains("##HD"), "{e}");

    // corrupted zlib stream in a ##DZ block: the first payload byte (zlib CMF) after the 24 byte block header and the
    // 24 byte DZ fields
    let pos = DZ_HL.windows(4).position(|w| w == b"##DZ").expect("a DZ block in the fixture");
    let mut bad = DZ_HL.to_vec();
    bad[pos + 48] = 0x00;
    let e = read_daq_bytes("badz.mf4", &bad).expect_err("corrupt zlib stream");
    assert!(e.contains("inflate"), "{e}");
}
