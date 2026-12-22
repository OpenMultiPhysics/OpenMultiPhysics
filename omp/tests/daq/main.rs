//! DAQ ingestion (NI TDMS, ASAM MDF4, HDF5, oscilloscope CSV), PMSM efficiency maps and drive cycles, report templates.

#[path = "../common/mod.rs"]
mod common;

mod builders;
mod csv_header_variants;
mod drive_cycle_published_values;
mod effmap_mtpa_closed_form;
mod hdf5_daq_roundtrip;
mod hdf5_libhdf5_fixtures;
mod mdf4_sorted_conversions;
mod mdf4_spec_fixtures;
mod mdf4_unsorted_compressed;
mod report_rendering;
mod tdms_contiguous_segments;
mod tdms_daqmx_scaler;
mod tdms_interleaved_bigendian;
mod tdms_spec_fixtures;
