//! HDF5 measurement-file reader against files written by the HDF Group reference library, not by this repository.
//!
//! `fixtures/daq_libhdf5.h5` was written by `fixtures/gen_daq_libhdf5.c` (libhdf5 2.2.0, built with `h5cc`; Python's
//! `h5py` is not installed on the development machine) with the file format restricted to the oldest layout
//! (`H5Pset_libver_bounds(EARLIEST, LATEST)`: superblock v0, symbol-table groups, v1 object headers, v1 chunk B-tree,
//! the layout of libhdf5 1.8 and h5py defaults). The file contents were cross-checked with `h5dump`. Expected values are
//! the arrays the C program writes, copied here by hand.
//!
//! Contents: `/bench/force` f64 with `units`, `wf_increment`, `wf_start_offset`; `/bench/rpm` i32 with `unit_string`
//! and integer `sample_interval` / `start_time`; `/bench/status` u8 without attributes; `/grp_attr/volt` f32 and
//! `/grp_attr/ticks` i64 with the timing attributes on the parent group; `/log/time` f64 and `/log/temp` f64 (chunked,
//! shuffle + deflate); `/skip/*` datasets that cannot be channels (big-endian i32, i16, 2-D f64, fixed strings) next to
//! one good f64; `/vlen_unit/v` f64 whose `unit` attribute is a variable-length UTF-8 string (how h5py stores a Python
//! `str` attribute).
//!
//! `fixtures/daq_libhdf5_v2.h5` is written with the library default of the 2.x series (superblock v2, v2 object
//! headers). The reader documents superblock v0 / v1 only, so it must answer with an error, not with garbage.
//!
//! All sample values are binary fractions or integers below 2^53, so they are compared exactly; time bases
//! `t0 + k dt` with decimal `dt` are compared to 1e-15 (one multiply and one add).

use omp::daq::{DaqChannel, DaqFile, DaqFormat, h5, read_daq_bytes};

const FILE: &[u8] = include_bytes!("fixtures/daq_libhdf5.h5");
const V2: &[u8] = include_bytes!("fixtures/daq_libhdf5_v2.h5");

fn chan<'a>(d: &'a DaqFile, name: &str) -> &'a DaqChannel {
    d.find(name).unwrap_or_else(|| panic!("channel {name} missing in {:?}; warnings {:?}", d.channel_names(), d.warnings))
}

fn close(got: &[f64], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: {got:?} vs {want:?}");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tol, "{what}[{k}]: got {g:e}, expected {w:e}");
    }
}

#[test]
fn hdf5_dataset_attributes_give_units_and_time_base() {
    let d = read_daq_bytes("meas.h5", FILE).expect("libhdf5 fixture");
    assert_eq!(d.format, DaqFormat::Hdf5);

    // f64 with fixed-length string unit and float timing attributes
    let f = chan(&d, "bench/force");
    assert_eq!(f.values, [10.0, 12.5, 15.0, 17.5, 20.0]);
    assert_eq!(f.unit, "N");
    assert_eq!((f.t0, f.dt), (-0.004, 0.002));
    close(&f.times(), &[-0.004, -0.002, 0.0, 0.002, 0.004], 1e-15, "force time base");

    // i32 with `unit_string` and timing given as integer attributes (i64 `sample_interval`, i32 `start_time`)
    let r = chan(&d, "bench/rpm");
    assert_eq!(r.values, [1000.0, -1500.0, 2000.0, -2500.0, 3000.0]);
    assert_eq!(r.unit, "rpm");
    assert_eq!((r.t0, r.dt), (10.0, 1.0));
    assert_eq!(r.times(), [10.0, 11.0, 12.0, 13.0, 14.0]);

    // u8 without attributes: no unit, no time axis, the sample index
    let s = chan(&d, "bench/status");
    assert_eq!(s.values, [0.0, 1.0, 1.0, 0.0, 255.0]);
    assert_eq!(s.unit, "");
    assert_eq!(s.dt, 0.0);
    assert_eq!(s.times(), [0.0, 1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn hdf5_timing_attributes_of_the_parent_group_and_wide_types() {
    let d = read_daq_bytes("meas.h5", FILE).expect("libhdf5 fixture");
    // f32 channel; wf_increment 0.5 and start_time 100 are attributes of the group
    let v = chan(&d, "grp_attr/volt");
    assert_eq!(v.values, [0.25, 0.5, -0.75, 1.5]);
    assert_eq!(v.unit, "V");
    assert_eq!((v.t0, v.dt), (100.0, 0.5));
    assert_eq!(v.times(), [100.0, 100.5, 101.0, 101.5]);
    // i64 beyond 32 bit, up to 2^53 (exactly representable as f64)
    let t = chan(&d, "grp_attr/ticks");
    assert_eq!(t.values, [-4_000_000_000.0, 0.0, 4_000_000_000.0, 9_007_199_254_740_992.0]);
    assert_eq!((t.t0, t.dt), (100.0, 0.5));
}

#[test]
fn hdf5_sibling_time_dataset_and_chunked_deflate_dataset() {
    let d = read_daq_bytes("meas.h5", FILE).expect("libhdf5 fixture");
    let time = [0.0, 0.1, 0.3, 0.6];
    let t = chan(&d, "log/time");
    assert_eq!(t.values, time);
    assert_eq!(t.unit, "s");
    // `temp` is stored in 2 chunks of 2 values with the shuffle and deflate filters
    let temp = chan(&d, "log/temp");
    assert_eq!(temp.values, [20.0, 21.0, 23.0, 26.0]);
    assert_eq!(temp.unit, "degC");
    assert_eq!(temp.times(), time);
}

#[test]
fn hdf5_unusable_datasets_are_reported_and_skipped() {
    let d = read_daq_bytes("meas.h5", FILE).expect("libhdf5 fixture");
    let names = d.channel_names();
    assert!(names.contains(&"skip/good".to_string()), "{names:?}");
    assert_eq!(chan(&d, "skip/good").values, [1.0, 2.0]);
    for bad in ["be32", "i16", "mat", "text"] {
        assert!(!names.iter().any(|n| n == &format!("skip/{bad}")), "skip/{bad} must not be a channel: {names:?}");
        assert!(
            d.warnings.iter().any(|w| w.contains(&format!("/skip/{bad}"))),
            "no warning names /skip/{bad}: {:?}",
            d.warnings
        );
    }
}

#[test]
fn hdf5_variable_length_string_attribute_gives_the_unit() {
    // h5py writes `ds.attrs["unit"] = "V"` as a variable-length UTF-8 string. The dataset must still be a channel.
    let d = read_daq_bytes("meas.h5", FILE).expect("libhdf5 fixture");
    let v = chan(&d, "vlen_unit/v");
    assert_eq!(v.values, [1.5, 2.5, 3.5]);
    assert_eq!(v.unit, "V");
}

#[test]
fn hdf5_malformed_files_are_rejected() {
    // cut inside the file: the end-of-file address of the superblock is beyond the data
    let e = read_daq_bytes("cut.h5", &FILE[..4000]).expect_err("truncated file");
    assert!(e.contains("truncated"), "{e}");
    // cut inside the superblock
    assert!(read_daq_bytes("cut_sb.h5", &FILE[..60]).is_err());
    // wrong signature (read_daq_bytes would route this to the CSV reader)
    let mut bad = FILE.to_vec();
    bad[1] = b'X';
    let e = h5::read_hdf5("sig.h5", &bad).expect_err("bad signature");
    assert!(e.contains("not a valid HDF5 file"), "{e}");
    // superblock version 2 (default of libhdf5 2.x): outside the documented v0 / v1 support, rejected
    let e = read_daq_bytes("v2.h5", V2).expect_err("superblock v2");
    assert!(e.contains("superblock version 2"), "{e}");
}
