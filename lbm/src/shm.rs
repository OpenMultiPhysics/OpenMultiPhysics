//! Cross-platform file-backed `mmap` shared-memory dual-ring bulk transport for `omp-lbm` IPC.
//!
//! Layout of a backing file of size `2 * half_bytes` (page-aligned):
//! - Region A (`[0 .. half_bytes)`): Host (`omp`) -> Helper (`omp-lbm`) bulk payloads (`IBM`,
//!   `PROBES`, `VFORCE`, `SOURCE`, `PSEED`, `REACT`, `DEP_FIELD`, `MESH`, `POLY`).
//! - Region B (`[half_bytes .. 2 * half_bytes)`): Helper (`omp-lbm`) -> Host (`omp`) bulk
//!   payloads (`IBMF`, `PART`, `FIELD`, `VOLUME`).
//!
//! Because the two directions occupy strictly disjoint address ranges and control framing stays
//! on `stdin`/`stdout` pipes, no cross-process mutex is needed: pipe `write()` -> `read()` plus
//! `Release`/`Acquire` atomic fences provide happens-before ordering, while preserving full
//! process crash isolation and seamless fallback to pipe transport when SHM is unavailable or a
//! payload exceeds `half_bytes`.

use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering, fence};

/// Payloads at or above this byte size (4 KB) use shared-memory transport when attached.
pub const SHM_THRESHOLD_BYTES: usize = 4096;

/// Default total backing-file size in bytes (32 MB sparse file = 16 MB per direction).
pub const DEFAULT_SHM_TOTAL_BYTES: usize = 32 * 1024 * 1024;

/// Minimum allowed total SHM size in bytes (2 MB = 1 MB per direction).
pub const MIN_SHM_TOTAL_BYTES: usize = 2 * 1024 * 1024;

/// Maximum allowed total SHM size in bytes (1024 MB = 512 MB per direction).
pub const MAX_SHM_TOTAL_BYTES: usize = 1024 * 1024 * 1024;

const PAGE_ALIGN: usize = 4096;
const PAYLOAD_ALIGN: usize = 16;

#[inline]
const fn align_up(n: usize, align: usize) -> usize {
    (n + (align - 1)) & !(align - 1)
}

#[cfg(all(unix, target_pointer_width = "64"))]
mod os_map {
    use std::ffi::{c_int, c_void};
    use std::fs::File;
    use std::io;
    use std::os::fd::AsRawFd;

    const PROT_READ: c_int = 0x1;
    const PROT_WRITE: c_int = 0x2;
    const MAP_SHARED: c_int = 0x1;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
    }

    pub struct RawMap {
        pub ptr: *mut u8,
        pub len: usize,
    }

    pub fn map_file(file: &File, len: usize) -> io::Result<RawMap> {
        let fd = file.as_raw_fd();
        let map_failed = (!0usize) as *mut c_void;
        // SAFETY: `fd` is a valid open read/write file descriptor of size >= `len`, `len > 0`.
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                fd,
                0,
            )
        };
        if ptr.is_null() || ptr == map_failed {
            return Err(io::Error::last_os_error());
        }
        Ok(RawMap {
            ptr: ptr.cast::<u8>(),
            len,
        })
    }

    impl Drop for RawMap {
        fn drop(&mut self) {
            if !self.ptr.is_null() && self.len > 0 {
                // SAFETY: `ptr` and `len` came from a successful `mmap` call in `map_file`.
                unsafe {
                    let _ = munmap(self.ptr.cast::<c_void>(), self.len);
                }
            }
        }
    }
}

#[cfg(windows)]
mod os_map {
    use std::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::windows::io::AsRawHandle;

    const PAGE_READWRITE: u32 = 0x04;
    const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(
            h_file: *mut c_void,
            lp_file_mapping_attributes: *mut c_void,
            fl_protect: u32,
            dw_maximum_size_high: u32,
            dw_maximum_size_low: u32,
            lp_name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            h_file_mapping_object: *mut c_void,
            dw_desired_access: u32,
            dw_file_offset_high: u32,
            dw_file_offset_low: u32,
            dw_number_of_bytes_to_map: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    pub struct RawMap {
        pub ptr: *mut u8,
        pub len: usize,
        handle: *mut c_void,
    }

    pub fn map_file(file: &File, len: usize) -> io::Result<RawMap> {
        let h_file = file.as_raw_handle().cast::<c_void>();
        let len_u64 = len as u64;
        let hi = (len_u64 >> 32) as u32;
        let lo = (len_u64 & 0xFFFF_FFFF) as u32;
        // SAFETY: `h_file` is a valid open read/write file handle of size >= `len`.
        let handle = unsafe {
            CreateFileMappingW(
                h_file,
                std::ptr::null_mut(),
                PAGE_READWRITE,
                hi,
                lo,
                std::ptr::null(),
            )
        };
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `handle` is a valid file-mapping handle of size >= `len`.
        let ptr = unsafe { MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, len) };
        if ptr.is_null() {
            let err = io::Error::last_os_error();
            // SAFETY: `handle` is non-null and owned here.
            unsafe {
                let _ = CloseHandle(handle);
            }
            return Err(err);
        }
        Ok(RawMap {
            ptr: ptr.cast::<u8>(),
            len,
            handle,
        })
    }

    impl Drop for RawMap {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: `ptr` came from a successful `MapViewOfFile`.
                unsafe {
                    let _ = UnmapViewOfFile(self.ptr.cast::<c_void>());
                }
            }
            if !self.handle.is_null() {
                // SAFETY: `handle` came from a successful `CreateFileMappingW`.
                unsafe {
                    let _ = CloseHandle(self.handle);
                }
            }
        }
    }
}

#[cfg(not(any(all(unix, target_pointer_width = "64"), windows)))]
mod os_map {
    use std::fs::File;
    use std::io;

    pub struct RawMap {
        pub ptr: *mut u8,
        pub len: usize,
    }

    pub fn map_file(_file: &File, _len: usize) -> io::Result<RawMap> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "shared-memory mmap transport is not supported on this target",
        ))
    }
}

/// Helper-side (`omp-lbm`) file-backed shared-memory bulk channel.
///
/// - Reads Host -> Helper payloads from Region A (`[0 .. half_bytes)`).
/// - Writes Helper -> Host payloads into Region B (`[half_bytes .. 2 * half_bytes)`).
pub struct ShmChannel {
    map: os_map::RawMap,
    _file: File,
    half_bytes: usize,
    tx_cursor: usize,
    unlink_path: Option<PathBuf>,
}

// SAFETY: `ShmChannel` is owned exclusively by the single-threaded protocol loop.
unsafe impl Send for ShmChannel {}

impl ShmChannel {
    /// Creates a new backing file in the OS temp directory and maps `total_bytes` (rounded up
    /// to an even page multiple). Primarily used by tests and standalone callers; in production
    /// `omp` creates the backing file and `omp-lbm` opens it via [`ShmChannel::open`].
    pub fn create(total_bytes: usize) -> io::Result<(Self, PathBuf)> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let half = align_up((total_bytes / 2).max(MIN_SHM_TOTAL_BYTES / 2), PAGE_ALIGN)
            .min(MAX_SHM_TOTAL_BYTES / 2);
        let total = half * 2;
        let pid = std::process::id();
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("omp_lbm_shm_{pid}_{id}.bin"));
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)?;
        file.set_len(total as u64)?;
        let map = os_map::map_file(&file, total)?;
        Ok((
            Self {
                map,
                _file: file,
                half_bytes: half,
                tx_cursor: 0,
                unlink_path: Some(path.clone()),
            },
            path,
        ))
    }

    /// Opens an existing backing file created by the parent `omp` process and maps `total_bytes`.
    pub fn open(path: &Path, total_bytes: usize) -> io::Result<Self> {
        if !(MIN_SHM_TOTAL_BYTES..=MAX_SHM_TOTAL_BYTES).contains(&total_bytes)
            || !total_bytes.is_multiple_of(2 * PAGE_ALIGN)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("SHM_ATTACH: invalid size {total_bytes}"),
            ));
        }
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        let meta = file.metadata()?;
        if meta.len() < total_bytes as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "SHM_ATTACH: backing file too small ({} < {total_bytes})",
                    meta.len()
                ),
            ));
        }
        let map = os_map::map_file(&file, total_bytes)?;
        Ok(Self {
            map,
            _file: file,
            half_bytes: total_bytes / 2,
            tx_cursor: 0,
            unlink_path: None,
        })
    }

    /// Capacity in bytes of each directional ring (Host->Helper and Helper->Host).
    #[inline]
    pub fn half_bytes(&self) -> usize {
        self.half_bytes
    }

    /// Total mapped size in bytes (`2 * half_bytes`).
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.map.len
    }

    /// Resets the Helper -> Host Region B write cursor at the start of a reply block (e.g. `STEP`).
    /// Safe because Protocol v3 has at most one `STEP` reply in flight at a time and the host's
    /// reader thread copies all previous `STEP` payloads before signalling `@@OMP END`.
    #[inline]
    pub fn reset_tx_cursor(&mut self) {
        self.tx_cursor = 0;
    }

    /// Reads `count` little-endian `f32` values from Region A (`[offset .. offset + count * 4)`).
    pub fn read_rx_f32(&self, offset: usize, byte_len: usize, count: usize) -> Result<Vec<f32>, String> {
        let expected_bytes = count
            .checked_mul(4)
            .ok_or_else(|| "SHM: float count overflow".to_string())?;
        if byte_len != expected_bytes {
            return Err(format!(
                "SHM: payload byte length mismatch (descriptor={byte_len}, expected={expected_bytes})"
            ));
        }
        let end = offset
            .checked_add(byte_len)
            .ok_or_else(|| "SHM: offset overflow".to_string())?;
        if end > self.half_bytes {
            return Err(format!(
                "SHM: Region A read out of bounds ({offset}..{end} > {})",
                self.half_bytes
            ));
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        fence(Ordering::Acquire);
        // SAFETY: `end <= self.half_bytes <= self.map.len`, `self.map.ptr` is valid for `self.map.len` bytes,
        // and the host completed writing Region A before writing the pipe descriptor.
        let src = unsafe { std::slice::from_raw_parts(self.map.ptr.add(offset), byte_len) };
        #[cfg(target_endian = "little")]
        {
            let mut floats = vec![0.0_f32; count];
            bytemuck::cast_slice_mut::<f32, u8>(&mut floats).copy_from_slice(src);
            Ok(floats)
        }
        #[cfg(not(target_endian = "little"))]
        {
            let floats = src
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok(floats)
        }
    }

    /// Writes `data` in little-endian `f32` wire order into Region B (`[half_bytes .. 2 * half_bytes)`).
    ///
    /// Returns `Some((offset_in_region_b, byte_len))` if written to SHM, or `None` if `data` is
    /// smaller than [`SHM_THRESHOLD_BYTES`] or does not fit in the remaining Region B space for
    /// this reply block (caller then falls back cleanly to inline pipe bytes).
    pub fn write_tx_f32(&mut self, data: &[f32]) -> Option<(usize, usize)> {
        let byte_len = data.len().checked_mul(4)?;
        if byte_len < SHM_THRESHOLD_BYTES {
            return None;
        }
        let aligned = align_up(byte_len, PAYLOAD_ALIGN);
        let offset = self.tx_cursor;
        let end = offset.checked_add(aligned)?;
        if end > self.half_bytes {
            return None;
        }
        let abs_off = self.half_bytes + offset;
        // SAFETY: `abs_off + byte_len <= self.half_bytes + end <= 2 * self.half_bytes == self.map.len`,
        // and Region B is written exclusively by `omp-lbm`.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.map.ptr.add(abs_off), byte_len) };
        #[cfg(target_endian = "little")]
        {
            dst.copy_from_slice(bytemuck::cast_slice(data));
        }
        #[cfg(not(target_endian = "little"))]
        {
            for (chunk, &v) in dst.chunks_exact_mut(4).zip(data.iter()) {
                chunk.copy_from_slice(&v.to_le_bytes());
            }
        }
        fence(Ordering::Release);
        self.tx_cursor = end;
        Some((offset, byte_len))
    }

    /// Helper for tests: writes `data` into Region A (simulating the host process).
    #[cfg(test)]
    pub(crate) fn write_rx_f32_for_test(&mut self, offset: usize, data: &[f32]) -> usize {
        let byte_len = data.len() * 4;
        assert!(offset + byte_len <= self.half_bytes);
        // SAFETY: test-only write into valid Region A bounds.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.map.ptr.add(offset), byte_len) };
        for (chunk, &v) in dst.chunks_exact_mut(4).zip(data.iter()) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        fence(Ordering::Release);
        byte_len
    }

    /// Helper for tests: reads little-endian `f32` values from Region B (simulating the host process).
    #[cfg(test)]
    pub(crate) fn read_tx_f32_for_test(&self, offset: usize, byte_len: usize) -> Vec<f32> {
        assert!(offset + byte_len <= self.half_bytes);
        fence(Ordering::Acquire);
        // SAFETY: test-only read from valid Region B bounds.
        let src = unsafe {
            std::slice::from_raw_parts(self.map.ptr.add(self.half_bytes + offset), byte_len)
        };
        src.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
}

impl Drop for ShmChannel {
    fn drop(&mut self) {
        if let Some(path) = self.unlink_path.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shm_create_open_roundtrip_and_bounds() {
        let (mut host_side, path) = ShmChannel::create(MIN_SHM_TOTAL_BYTES).expect("create shm");
        let mut helper_side = ShmChannel::open(&path, host_side.total_bytes()).expect("open shm");
        assert_eq!(helper_side.half_bytes(), host_side.half_bytes());

        // Host -> Helper (Region A): 2048 floats = 8 KB (>= SHM_THRESHOLD_BYTES)
        let in_data: Vec<f32> = (0..2048).map(|i| (i as f32) * 0.25 - 100.0).collect();
        let bytes = host_side.write_rx_f32_for_test(0, &in_data);
        let read_back = helper_side.read_rx_f32(0, bytes, in_data.len()).unwrap();
        assert_eq!(read_back, in_data);

        // Out-of-bounds and length-mismatch checks
        assert!(helper_side.read_rx_f32(0, bytes + 4, in_data.len()).is_err());
        assert!(
            helper_side
                .read_rx_f32(helper_side.half_bytes() - 4, 8, 2)
                .is_err()
        );

        // Helper -> Host (Region B): below threshold returns None (pipe fallback)
        assert!(helper_side.write_tx_f32(&[1.0_f32; 16]).is_none());

        // Helper -> Host (Region B): above threshold writes and aligns cursor
        let out1: Vec<f32> = (0..1500).map(|i| (i as f32) * -1.5).collect();
        let (off1, len1) = helper_side.write_tx_f32(&out1).expect("tx1");
        assert_eq!(off1, 0);
        assert_eq!(len1, out1.len() * 4);
        assert_eq!(host_side.read_tx_f32_for_test(off1, len1), out1);

        let out2: Vec<f32> = (0..1200).map(|i| (i as f32) + 0.125).collect();
        let (off2, len2) = helper_side.write_tx_f32(&out2).expect("tx2");
        assert!(off2 >= len1 && off2.is_multiple_of(PAYLOAD_ALIGN));
        assert_eq!(host_side.read_tx_f32_for_test(off2, len2), out2);

        // Reset cursor reuses from offset 0
        helper_side.reset_tx_cursor();
        let (off3, len3) = helper_side.write_tx_f32(&out2).expect("tx3");
        assert_eq!(off3, 0);
        assert_eq!(host_side.read_tx_f32_for_test(off3, len3), out2);

        drop(helper_side);
        drop(host_side);
        assert!(!path.exists());
    }
}
