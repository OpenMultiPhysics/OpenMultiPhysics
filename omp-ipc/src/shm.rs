//! Cross-platform dual-ring SPSC shared-memory bulk transport for helper IPC.
//!
//! Layout of a shared region of size `2 * half_bytes` (page-aligned):
//! - Region A (`[0 .. half_bytes)`): Host (`omp`) -> Helper bulk payloads.
//! - Region B (`[half_bytes .. 2 * half_bytes)`): Helper -> Host bulk payloads.
//!
//! Because the two directions occupy strictly disjoint address ranges and control framing stays
//! on `stdin`/`stdout` pipes, no cross-process mutex is needed: pipe `write()` -> `read()` plus
//! `Release`/`Acquire` atomic fences provide happens-before ordering while preserving full
//! process crash isolation and seamless fallback to pipe transport when SHM is unavailable or a
//! payload exceeds `half_bytes`.
//!
//! Backing mechanism:
//! - On Unix: sparse file in the OS temp directory mapped with `mmap(MAP_SHARED)`, unlinked
//!   immediately after `SHM_ATTACH` so even abrupt `SIGKILL` leaks no temp files.
//! - On Windows: production [`create_pair`] uses an anonymous-style pagefile-backed section
//!   (`CreateFileMappingW(INVALID_HANDLE_VALUE, ...)` with a process-unique `Local\omp_shm_*`
//!   name), creating zero disk files and auto-releasing when all handles close (including on
//!   crash). File-backed [`create_file_pair`] / [`ShmChannel::create`] use
//!   `FILE_FLAG_DELETE_ON_CLOSE` and `FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE`.

use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering, fence};
use std::sync::{Arc, Mutex};

/// Payloads at or above this byte size (4 KB) use shared-memory transport when attached.
pub const SHM_THRESHOLD_BYTES: usize = 4096;

/// Default total backing size in bytes (32 MB = 16 MB per direction).
pub const DEFAULT_SHM_TOTAL_BYTES: usize = 32 * 1024 * 1024;

/// Minimum allowed total SHM size in bytes (2 MB = 1 MB per direction).
pub const MIN_SHM_TOTAL_BYTES: usize = 2 * 1024 * 1024;

/// Maximum allowed total SHM size in bytes (1024 MB = 512 MB per direction).
pub const MAX_SHM_TOTAL_BYTES: usize = 1024 * 1024 * 1024;

/// Page alignment for each directional ring half.
pub const PAGE_ALIGN: usize = 4096;

/// Alignment for payloads placed inside a ring half.
pub const PAYLOAD_ALIGN: usize = 16;

/// Prefix identifying Windows pagefile-backed named section objects in `SHM_ATTACH`.
#[cfg(windows)]
const PAGEFILE_NAME_PREFIX: &str = "Local\\omp_shm_";

/// Rounds `n` up to the next multiple of power-of-two `align`.
#[inline]
pub const fn align_up(n: usize, align: usize) -> usize {
    (n + (align - 1)) & !(align - 1)
}

#[inline]
fn normalize_half_bytes(total_bytes: usize) -> usize {
    align_up((total_bytes / 2).max(MIN_SHM_TOTAL_BYTES / 2), PAGE_ALIGN).min(MAX_SHM_TOTAL_BYTES / 2)
}

#[inline]
fn validate_total_bytes(total_bytes: usize) -> io::Result<()> {
    if !(MIN_SHM_TOTAL_BYTES..=MAX_SHM_TOTAL_BYTES).contains(&total_bytes)
        || !total_bytes.is_multiple_of(2 * PAGE_ALIGN)
    {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("SHM_ATTACH: invalid size {total_bytes}")));
    }
    Ok(())
}

#[cfg(unix)]
mod os_map {
    use std::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::fd::AsRawFd;

    pub struct RawMap {
        pub ptr: *mut u8,
        pub len: usize,
    }

    pub fn map_file(file: &File, len: usize) -> io::Result<RawMap> {
        let fd = file.as_raw_fd();
        // SAFETY: `fd` is a valid open read/write file descriptor of size >= `len`, and `len > 0`.
        let ptr =
            unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) };
        if ptr.is_null() || ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(RawMap { ptr: ptr.cast::<u8>(), len })
    }

    impl Drop for RawMap {
        fn drop(&mut self) {
            if !self.ptr.is_null() && self.len > 0 {
                // SAFETY: `ptr` and `len` come from a successful `libc::mmap` call in `map_file`.
                unsafe {
                    let _ = libc::munmap(self.ptr.cast::<c_void>(), self.len);
                }
            }
        }
    }
}

#[cfg(windows)]
mod os_map {
    use std::ffi::{OsStr, c_void};
    use std::fs::File;
    use std::io;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::AsRawHandle;

    const PAGE_READWRITE: u32 = 0x04;
    const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;
    const INVALID_HANDLE_VALUE: *mut c_void = (-1isize) as *mut c_void;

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
        fn OpenFileMappingW(dw_desired_access: u32, b_inherit_handle: i32, lp_name: *const u16) -> *mut c_void;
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

    fn wide_nul(s: &str) -> Vec<u16> {
        OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect()
    }

    pub struct RawMap {
        pub ptr: *mut u8,
        pub len: usize,
        handle: *mut c_void,
    }

    fn map_handle(handle: *mut c_void, len: usize) -> io::Result<RawMap> {
        // SAFETY: `handle` is a valid non-null file-mapping handle of size >= `len`.
        let ptr = unsafe { MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, len) };
        if ptr.is_null() {
            let err = io::Error::last_os_error();
            // SAFETY: `handle` is non-null and uniquely owned by this function on error.
            unsafe {
                let _ = CloseHandle(handle);
            }
            return Err(err);
        }
        Ok(RawMap { ptr: ptr.cast::<u8>(), len, handle })
    }

    pub fn map_file(file: &File, len: usize) -> io::Result<RawMap> {
        let h_file = file.as_raw_handle().cast::<c_void>();
        let len_u64 = len as u64;
        let hi = (len_u64 >> 32) as u32;
        let lo = (len_u64 & 0xFFFF_FFFF) as u32;
        // SAFETY: `h_file` is a valid open read/write file handle of size >= `len`.
        let handle =
            unsafe { CreateFileMappingW(h_file, std::ptr::null_mut(), PAGE_READWRITE, hi, lo, std::ptr::null()) };
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        map_handle(handle, len)
    }

    pub fn create_pagefile(name: &str, len: usize) -> io::Result<RawMap> {
        let wide = wide_nul(name);
        let len_u64 = len as u64;
        let hi = (len_u64 >> 32) as u32;
        let lo = (len_u64 & 0xFFFF_FFFF) as u32;
        // SAFETY: `INVALID_HANDLE_VALUE` requests a pagefile-backed section with no disk file;
        // `wide` is NUL-terminated UTF-16 valid for the call duration.
        let handle = unsafe {
            CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null_mut(), PAGE_READWRITE, hi, lo, wide.as_ptr())
        };
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        map_handle(handle, len)
    }

    pub fn open_pagefile(name: &str, len: usize) -> io::Result<RawMap> {
        let wide = wide_nul(name);
        // SAFETY: `wide` is NUL-terminated UTF-16 valid for the call duration.
        let handle = unsafe { OpenFileMappingW(FILE_MAP_ALL_ACCESS, 0, wide.as_ptr()) };
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        map_handle(handle, len)
    }

    impl Drop for RawMap {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: `ptr` came from a successful `MapViewOfFile` call.
                unsafe {
                    let _ = UnmapViewOfFile(self.ptr.cast::<c_void>());
                }
            }
            if !self.handle.is_null() {
                // SAFETY: `handle` came from a successful `CreateFileMappingW` / `OpenFileMappingW`.
                unsafe {
                    let _ = CloseHandle(self.handle);
                }
            }
        }
    }
}

#[cfg(not(any(unix, windows)))]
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

fn open_backing_file_create(path: &Path) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create(true).truncate(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE = 0x7
        // FILE_FLAG_DELETE_ON_CLOSE = 0x0400_0000
        opts.share_mode(0x7).custom_flags(0x0400_0000);
    }
    opts.open(path)
}

fn open_backing_file_existing(path: &Path) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        opts.share_mode(0x7);
    }
    opts.open(path)
}

fn next_shm_id() -> u64 {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    SEQ.fetch_add(1, Ordering::Relaxed)
}

fn temp_shm_path() -> PathBuf {
    std::env::temp_dir().join(format!("omp_lbm_shm_{}_{}.bin", std::process::id(), next_shm_id()))
}

struct ShmMapping {
    map: os_map::RawMap,
    _file: Option<File>,
    half_bytes: usize,
    path: Mutex<Option<PathBuf>>,
}

// SAFETY: `ShmTx` accesses only Region A `[0 .. half_bytes)` on the host writer thread, and
// `ShmRx` accesses only Region B `[half_bytes .. 2 * half_bytes)` on the host reader thread.
// Pipe framing with Release/Acquire fences synchronizes access across host and helper processes.
unsafe impl Send for ShmMapping {}
// SAFETY: Disjoint directional regions guarantee no concurrent mutation of the same byte range.
unsafe impl Sync for ShmMapping {}

impl Drop for ShmMapping {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.path.lock()
            && let Some(p) = guard.take()
        {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Host -> Helper Region A writer.
pub struct ShmTx {
    mapping: Arc<ShmMapping>,
    cursor: usize,
}

/// Helper -> Host Region B reader.
pub struct ShmRx {
    mapping: Arc<ShmMapping>,
}

/// Creates a file-backed dual-ring host pair `(tx, rx, path)` in the OS temp directory.
pub fn create_file_pair(total_bytes: usize) -> io::Result<(ShmTx, ShmRx, PathBuf)> {
    let half = normalize_half_bytes(total_bytes);
    let total = half * 2;
    let path = temp_shm_path();
    let file = open_backing_file_create(&path)?;
    file.set_len(total as u64)?;
    let map = os_map::map_file(&file, total)?;
    let mapping = Arc::new(ShmMapping {
        map,
        _file: Some(file),
        half_bytes: half,
        path: Mutex::new(Some(path.clone())),
    });
    Ok((ShmTx { mapping: mapping.clone(), cursor: 0 }, ShmRx { mapping }, path))
}

/// Creates a host dual-ring pair `(tx, rx, attach_target)`.
///
/// On Windows, uses a pagefile-backed `INVALID_HANDLE_VALUE` section named `Local\omp_shm_*`
/// (zero disk files, auto-destroyed when both processes exit or crash). On Unix, uses a sparse
/// temp file that the host unlinks immediately after `SHM_ATTACH`.
pub fn create_pair(total_bytes: usize) -> io::Result<(ShmTx, ShmRx, String)> {
    #[cfg(windows)]
    {
        let half = normalize_half_bytes(total_bytes);
        let total = half * 2;
        let name = format!("{PAGEFILE_NAME_PREFIX}{}_{}", std::process::id(), next_shm_id());
        let map = os_map::create_pagefile(&name, total)?;
        let mapping = Arc::new(ShmMapping { map, _file: None, half_bytes: half, path: Mutex::new(None) });
        Ok((ShmTx { mapping: mapping.clone(), cursor: 0 }, ShmRx { mapping }, name))
    }
    #[cfg(not(windows))]
    {
        let (tx, rx, path) = create_file_pair(total_bytes)?;
        let target = path
            .to_str()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "SHM temp path is not valid UTF-8"))?
            .to_string();
        Ok((tx, rx, target))
    }
}

impl ShmTx {
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.mapping.map.len
    }

    #[inline]
    pub fn half_bytes(&self) -> usize {
        self.mapping.half_bytes
    }

    #[inline]
    pub fn reset_cursor(&mut self) {
        self.cursor = 0;
    }

    #[inline]
    pub fn can_ever_fit(&self, byte_len: usize) -> bool {
        byte_len >= SHM_THRESHOLD_BYTES && align_up(byte_len, PAYLOAD_ALIGN) <= self.mapping.half_bytes
    }

    #[inline]
    pub fn can_fit_at_cursor(&self, byte_len: usize) -> bool {
        let aligned = align_up(byte_len, PAYLOAD_ALIGN);
        self.cursor.checked_add(aligned).is_some_and(|end| end <= self.mapping.half_bytes)
    }

    /// Unlinks the backing file early on Unix once both processes hold open `mmap` views,
    /// preventing leaked temp files even on abrupt `SIGKILL`. No-op for pagefile-backed mappings.
    pub fn unlink_backing_file(&self) {
        if let Ok(mut guard) = self.mapping.path.lock()
            && let Some(p) = guard.take()
        {
            let _ = std::fs::remove_file(p);
        }
    }

    /// Writes `data` in little-endian `f32` wire order into Region A at `self.cursor`.
    pub fn write_f32(&mut self, data: &[f32]) -> Option<(usize, usize)> {
        let byte_len = data.len().checked_mul(4)?;
        if byte_len < SHM_THRESHOLD_BYTES {
            return None;
        }
        let aligned = align_up(byte_len, PAYLOAD_ALIGN);
        let offset = self.cursor;
        let end = offset.checked_add(aligned)?;
        if end > self.mapping.half_bytes {
            return None;
        }
        // SAFETY: Region A `[0..half_bytes)` is written exclusively by `ShmTx`, and `offset + byte_len <= end <= half_bytes`.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.mapping.map.ptr.add(offset), byte_len) };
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
        self.cursor = end;
        Some((offset, byte_len))
    }

    /// Writes raw bytes into Region A at `self.cursor`.
    pub fn write_bytes(&mut self, data: &[u8]) -> Option<(usize, usize)> {
        let byte_len = data.len();
        if byte_len < SHM_THRESHOLD_BYTES {
            return None;
        }
        let aligned = align_up(byte_len, PAYLOAD_ALIGN);
        let offset = self.cursor;
        let end = offset.checked_add(aligned)?;
        if end > self.mapping.half_bytes {
            return None;
        }
        // SAFETY: Region A `[0..half_bytes)` is written exclusively by `ShmTx`, and `offset + byte_len <= end <= half_bytes`.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.mapping.map.ptr.add(offset), byte_len) };
        dst.copy_from_slice(data);
        fence(Ordering::Release);
        self.cursor = end;
        Some((offset, byte_len))
    }
}

impl ShmRx {
    /// Copies `len` bytes from Region B `[offset .. offset + len)` into `dst`.
    pub fn read_into(&self, offset: usize, len: usize, dst: &mut Vec<u8>) -> bool {
        let Some(end) = offset.checked_add(len) else {
            return false;
        };
        if end > self.mapping.half_bytes {
            return false;
        }
        fence(Ordering::Acquire);
        dst.resize(len, 0);
        if len > 0 {
            let abs_off = self.mapping.half_bytes + offset;
            // SAFETY: `abs_off + len <= 2 * half_bytes == map.len` and the helper finished
            // writing Region B before emitting the stdout pipe descriptor.
            let src = unsafe { std::slice::from_raw_parts(self.mapping.map.ptr.add(abs_off), len) };
            dst.copy_from_slice(src);
        }
        true
    }

    /// Writes test bytes into Region B (simulating the helper process in unit tests).
    #[doc(hidden)]
    pub fn write_region_b_for_test(&self, offset: usize, bytes: &[u8]) {
        assert!(offset + bytes.len() <= self.mapping.half_bytes);
        let abs_off = self.mapping.half_bytes + offset;
        // SAFETY: Caller verified `offset + bytes.len() <= half_bytes`, so `abs_off + bytes.len() <= map.len`.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.mapping.map.ptr.add(abs_off), bytes.len()) };
        dst.copy_from_slice(bytes);
        fence(Ordering::Release);
    }

    /// Reads test bytes from Region A (simulating the helper process in unit tests).
    #[doc(hidden)]
    pub fn read_region_a_for_test(&self, offset: usize, len: usize) -> Vec<u8> {
        assert!(offset + len <= self.mapping.half_bytes);
        fence(Ordering::Acquire);
        // SAFETY: Caller verified `offset + len <= half_bytes <= map.len`.
        let src = unsafe { std::slice::from_raw_parts(self.mapping.map.ptr.add(offset), len) };
        src.to_vec()
    }
}

/// Helper-side shared-memory bulk channel.
///
/// - Reads Host -> Helper payloads from Region A (`[0 .. half_bytes)`).
/// - Writes Helper -> Host payloads into Region B (`[half_bytes .. 2 * half_bytes)`).
pub struct ShmChannel {
    map: os_map::RawMap,
    _file: Option<File>,
    half_bytes: usize,
    tx_cursor: usize,
    unlink_path: Option<PathBuf>,
}

// SAFETY: `ShmChannel` is owned exclusively by a single-threaded helper protocol loop.
unsafe impl Send for ShmChannel {}

impl ShmChannel {
    /// Creates a new file-backed dual-ring channel in the OS temp directory.
    pub fn create(total_bytes: usize) -> io::Result<(Self, PathBuf)> {
        let half = normalize_half_bytes(total_bytes);
        let total = half * 2;
        let path = temp_shm_path();
        let file = open_backing_file_create(&path)?;
        file.set_len(total as u64)?;
        let map = os_map::map_file(&file, total)?;
        Ok((
            Self { map, _file: Some(file), half_bytes: half, tx_cursor: 0, unlink_path: Some(path.clone()) },
            path,
        ))
    }

    /// Opens an existing backing file (or Windows pagefile-backed `Local\omp_shm_*` name) and
    /// maps `total_bytes`.
    pub fn open(path: &Path, total_bytes: usize) -> io::Result<Self> {
        validate_total_bytes(total_bytes)?;
        #[cfg(windows)]
        if let Some(s) = path.to_str()
            && s.starts_with(PAGEFILE_NAME_PREFIX)
        {
            let map = os_map::open_pagefile(s, total_bytes)?;
            return Ok(Self { map, _file: None, half_bytes: total_bytes / 2, tx_cursor: 0, unlink_path: None });
        }
        let file = open_backing_file_existing(path)?;
        let meta = file.metadata()?;
        if meta.len() < total_bytes as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("SHM_ATTACH: backing file too small ({} < {total_bytes})", meta.len()),
            ));
        }
        let map = os_map::map_file(&file, total_bytes)?;
        Ok(Self { map, _file: Some(file), half_bytes: total_bytes / 2, tx_cursor: 0, unlink_path: None })
    }

    /// Opens an attach descriptor string returned by [`create_pair`].
    pub fn open_target(target: &str, total_bytes: usize) -> io::Result<Self> {
        Self::open(Path::new(target), total_bytes)
    }

    #[inline]
    pub fn half_bytes(&self) -> usize {
        self.half_bytes
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.map.len
    }

    #[inline]
    pub fn reset_tx_cursor(&mut self) {
        self.tx_cursor = 0;
    }

    /// Reads `count` little-endian `f32` values from Region A (`[offset .. offset + count * 4)`).
    pub fn read_rx_f32(&self, offset: usize, byte_len: usize, count: usize) -> Result<Vec<f32>, String> {
        let expected_bytes = count.checked_mul(4).ok_or_else(|| "SHM: float count overflow".to_string())?;
        if byte_len != expected_bytes {
            return Err(format!(
                "SHM: payload byte length mismatch (descriptor={byte_len}, expected={expected_bytes})"
            ));
        }
        let end = offset.checked_add(byte_len).ok_or_else(|| "SHM: offset overflow".to_string())?;
        if end > self.half_bytes {
            return Err(format!("SHM: Region A read out of bounds ({offset}..{end} > {})", self.half_bytes));
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        fence(Ordering::Acquire);
        // SAFETY: `end <= self.half_bytes <= self.map.len`, `self.map.ptr` is valid for `self.map.len` bytes,
        // and the host completed writing Region A before sending the pipe descriptor.
        let src = unsafe { std::slice::from_raw_parts(self.map.ptr.add(offset), byte_len) };
        #[cfg(target_endian = "little")]
        {
            let mut floats = vec![0.0_f32; count];
            bytemuck::cast_slice_mut::<f32, u8>(&mut floats).copy_from_slice(src);
            Ok(floats)
        }
        #[cfg(not(target_endian = "little"))]
        {
            let floats = src.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            Ok(floats)
        }
    }

    /// Writes `data` in little-endian `f32` wire order into Region B (`[half_bytes .. 2 * half_bytes)`).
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
        // and Region B is written exclusively by the helper process.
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

    /// Writes raw bytes into Region B (`[half_bytes .. 2 * half_bytes)`).
    pub fn write_tx_bytes(&mut self, data: &[u8]) -> Option<(usize, usize)> {
        let byte_len = data.len();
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
        // and Region B is written exclusively by the helper process.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.map.ptr.add(abs_off), byte_len) };
        dst.copy_from_slice(data);
        fence(Ordering::Release);
        self.tx_cursor = end;
        Some((offset, byte_len))
    }

    /// Helper for tests: writes `data` into Region A (simulating the host process).
    #[doc(hidden)]
    pub fn write_rx_f32_for_test(&mut self, offset: usize, data: &[f32]) -> usize {
        let byte_len = data.len() * 4;
        assert!(offset + byte_len <= self.half_bytes);
        // SAFETY: Caller verified `offset + byte_len <= half_bytes <= map.len`.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.map.ptr.add(offset), byte_len) };
        for (chunk, &v) in dst.chunks_exact_mut(4).zip(data.iter()) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        fence(Ordering::Release);
        byte_len
    }

    /// Helper for tests: reads little-endian `f32` values from Region B (simulating the host process).
    #[doc(hidden)]
    pub fn read_tx_f32_for_test(&self, offset: usize, byte_len: usize) -> Vec<f32> {
        assert!(offset + byte_len <= self.half_bytes);
        fence(Ordering::Acquire);
        // SAFETY: Caller verified `offset + byte_len <= half_bytes`, so `half_bytes + offset + byte_len <= map.len`.
        let src = unsafe { std::slice::from_raw_parts(self.map.ptr.add(self.half_bytes + offset), byte_len) };
        src.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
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

        let in_data: Vec<f32> = (0..2048).map(|i| (i as f32) * 0.25 - 100.0).collect();
        let bytes = host_side.write_rx_f32_for_test(0, &in_data);
        assert_eq!(helper_side.read_rx_f32(0, bytes, in_data.len()).unwrap(), in_data);
        assert!(helper_side.read_rx_f32(0, bytes + 4, in_data.len()).is_err());
        assert!(helper_side.read_rx_f32(helper_side.half_bytes() - 4, 8, 2).is_err());
        assert!(helper_side.write_tx_f32(&[1.0_f32; 16]).is_none());

        let out1: Vec<f32> = (0..1500).map(|i| (i as f32) * -1.5).collect();
        let (off1, len1) = helper_side.write_tx_f32(&out1).expect("tx1");
        assert_eq!(off1, 0);
        assert_eq!(len1, out1.len() * 4);
        assert_eq!(host_side.read_tx_f32_for_test(off1, len1), out1);

        let out2: Vec<f32> = (0..1200).map(|i| (i as f32) + 0.125).collect();
        let (off2, len2) = helper_side.write_tx_f32(&out2).expect("tx2");
        assert!(off2 >= len1 && off2.is_multiple_of(PAYLOAD_ALIGN));
        assert_eq!(host_side.read_tx_f32_for_test(off2, len2), out2);

        helper_side.reset_tx_cursor();
        let (off3, len3) = helper_side.write_tx_f32(&out2).expect("tx3");
        assert_eq!(off3, 0);
        assert_eq!(host_side.read_tx_f32_for_test(off3, len3), out2);

        drop(helper_side);
        drop(host_side);
        assert!(!path.exists());
    }

    #[test]
    fn shm_pair_host_tx_rx_roundtrip() {
        let (mut tx, rx, target) = create_pair(MIN_SHM_TOTAL_BYTES).expect("create pair");
        let helper = ShmChannel::open_target(&target, tx.total_bytes()).expect("open target");
        let data: Vec<f32> = (0..1024).map(|i| i as f32 * 0.5).collect();
        assert!(tx.write_f32(&[1.0_f32; 4]).is_none());
        let (off, len) = tx.write_f32(&data).expect("write region A");
        assert_eq!(helper.read_rx_f32(off, len, data.len()).unwrap(), data);

        let mut dst = Vec::new();
        let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        rx.write_region_b_for_test(0, &raw);
        assert!(rx.read_into(0, raw.len(), &mut dst));
        assert_eq!(dst, raw);

        tx.unlink_backing_file();
        drop(helper);
        drop(tx);
        drop(rx);
    }
}
