//! Client of the `omp-lbm` Protocol v3 helper process (`lbm/PROTOCOL.md`):
//! locating the executable, starting it, sending commands and reading the reply blocks.
//!
//! The helper prints engine diagnostics on stderr; a thread keeps its last lines for error messages.
//! A second thread reads stdout, so a helper that exits or stops answering ends a wait with an
//! error instead of blocking the run.

use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::ThreadId;
use std::time::Duration;

/// Folders searched for the unified multi-call `omp-gpu` helper (`OMP_GPU_DIR`, `lib/gpu`,
/// package roots, and workspace `target/{dist,release,debug}`).
pub fn gpu_search_dirs() -> Vec<PathBuf> {
    let mut v = vec![];
    if let Some(d) = std::env::var_os("OMP_GPU_DIR")
        && !d.is_empty()
    {
        v.push(PathBuf::from(d));
    }
    for r in crate::platform::roots() {
        v.push(r.join("lib").join("gpu"));
        v.push(r.clone());
    }
    v.push(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../target/dist")));
    v.push(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../target/release")));
    v.push(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../target/debug")));
    v
}

/// Path of the unified multi-call `omp-gpu` helper executable, if installed.
pub fn locate_gpu() -> Option<PathBuf> {
    let file = if cfg!(windows) { "omp-gpu.exe" } else { "omp-gpu" };
    gpu_search_dirs().into_iter().map(|d| d.join(file)).find(|p| p.is_file())
}

/// Folders searched for the standalone `omp-lbm` helper (`OMP_LBM_DIR`, `lib/lbm`, package roots,
/// and workspace `target/{dist,release,debug}`).
pub fn lbm_search_dirs() -> Vec<PathBuf> {
    let mut v = vec![];
    if let Some(d) = std::env::var_os("OMP_LBM_DIR")
        && !d.is_empty()
    {
        v.push(PathBuf::from(d));
    }
    for r in crate::platform::roots() {
        v.push(r.join("lib").join("lbm"));
        v.push(r.clone());
    }
    v.push(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../target/dist")));
    v.push(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../target/release")));
    v.push(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../target/debug")));
    v
}

/// Path of the standalone `omp-lbm` Protocol v3 helper executable, if installed.
pub fn locate_lbm_standalone() -> Option<PathBuf> {
    let file = if cfg!(windows) { "omp-lbm.exe" } else { "omp-lbm" };
    lbm_search_dirs().into_iter().map(|d| d.join(file)).find(|p| p.is_file())
}

/// Path of the `omp-lbm` Protocol v3 helper executable (or the unified `omp-gpu` fallback), if installed.
pub fn locate_lbm() -> Option<PathBuf> {
    locate_lbm_standalone().or_else(locate_gpu)
}

fn resolve_lbm_cmd() -> Option<(PathBuf, Option<&'static str>)> {
    if let Some(path) = locate_lbm_standalone() {
        return Some((path, None));
    }
    locate_gpu().map(|path| (path, Some("lbm")))
}

enum Msg {
    Line(String),
    /// payload with the line that announced it
    Bin(String, Vec<u8>),
    Eof,
}

/// A reply block: the protocol lines (without "@@OMP ") and its binary payloads (`payload`: the first one,
/// `more`: the following ones, in the order of their lines).
#[derive(Default, Debug)]
pub struct Reply {
    pub lines: Vec<String>,
    pub payload: Option<Vec<u8>>,
    pub more: Vec<Vec<u8>>,
    /// payloads of the immersed boundary marker sets: (fields of the IBMF line after the tag, bytes)
    pub ibm: Vec<(Vec<String>, Vec<u8>)>,
    /// payloads of the Lagrangian particle sets: (fields of the PART line after the tag, bytes)
    pub part: Vec<(Vec<String>, Vec<u8>)>,
}

impl Reply {
    /// The fields of the first line starting with `tag` (tag excluded).
    pub fn first(&self, tag: &str) -> Option<Vec<&str>> {
        self.lines.iter().find_map(|l| {
            let mut it = l.split_whitespace();
            (it.next() == Some(tag)).then(|| it.collect())
        })
    }
    /// The fields of every line starting with `tag`.
    pub fn all(&self, tag: &str) -> Vec<Vec<&str>> {
        self.lines
            .iter()
            .filter_map(|l| {
                let mut it = l.split_whitespace();
                (it.next() == Some(tag)).then(|| it.collect())
            })
            .collect()
    }
}

/// Flush and drain pipelined commands once queued stdin bytes exceed this threshold so pipe
/// buffers on macOS/Linux/Windows never fill up and deadlock large binary payloads.
const PIPELINE_FLUSH_BYTES: usize = 32 * 1024;

/// Grid-cell threshold above which concurrent `omp-lbm` helper processes targeting the *same*
/// GPU device index default to 1 active `STEP`/`START` at a time (anti-thrashing performance
/// tuning for GPU L2/VRAM bandwidth; override via `OMP_LBM_GPU_CONCURRENCY=N`, `0` = unlimited).
const GPU_CONCURRENCY_LARGE_GRID_CELLS: usize = 250_000;

/// Reads `OMP_LBM_GPU_CONCURRENCY` once (`Some(0)` = unlimited, `Some(n)` = max `n` concurrent
/// large-grid dispatches per GPU device index, `None` = default policy).
fn gpu_concurrency_env() -> Option<usize> {
    static VAL: OnceLock<Option<usize>> = OnceLock::new();
    *VAL.get_or_init(|| std::env::var("OMP_LBM_GPU_CONCURRENCY").ok().and_then(|s| s.trim().parse::<usize>().ok()))
}

/// Effective per-GPU concurrency limit for a domain with `n_cells` cells (`None` = unlimited).
#[inline]
fn gpu_concurrency_limit(n_cells: usize) -> Option<usize> {
    match gpu_concurrency_env() {
        Some(0) => None,
        Some(n) => Some(n),
        None => (n_cells > GPU_CONCURRENCY_LARGE_GRID_CELLS).then_some(1),
    }
}

#[derive(Default)]
struct GpuDeviceSem {
    active_threads: Mutex<HashMap<ThreadId, usize>>,
    cv: Condvar,
}

/// RAII permit holding one concurrency slot on a specific GPU `device_id`.
/// Re-entrant on the same thread so a single thread driving multiple domains cannot self-deadlock.
pub(crate) struct GpuStepPermit {
    sem: Arc<GpuDeviceSem>,
    tid: ThreadId,
}

impl Drop for GpuStepPermit {
    fn drop(&mut self) {
        let mut map = self.sem.active_threads.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cnt) = map.get_mut(&self.tid) {
            if *cnt <= 1 {
                map.remove(&self.tid);
                self.sem.cv.notify_one();
            } else {
                *cnt -= 1;
            }
        }
    }
}

fn acquire_gpu_permit(device_id: usize, limit: usize) -> GpuStepPermit {
    static MAP: OnceLock<Mutex<HashMap<usize, Arc<GpuDeviceSem>>>> = OnceLock::new();
    let sem = {
        let mut guard = MAP.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap_or_else(|e| e.into_inner());
        guard.entry(device_id).or_insert_with(|| Arc::new(GpuDeviceSem::default())).clone()
    };
    let tid = std::thread::current().id();
    let mut active = sem.active_threads.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some(cnt) = active.get_mut(&tid) {
            *cnt += 1;
            break;
        }
        if active.len() < limit {
            active.insert(tid, 1);
            break;
        }
        active = sem.cv.wait(active).unwrap_or_else(|e| e.into_inner());
    }
    drop(active);
    GpuStepPermit { sem, tid }
}

/// Acquires RAII concurrency permits for all throttled GPU slots in canonical ascending
/// `device_id` order (deduplicated per device using the strictest limit), preventing AB-BA
/// deadlocks when multiple cases concurrently drive multi-GPU domain sets.
pub(crate) fn acquire_gpu_permits_ordered(slots: impl IntoIterator<Item = (usize, usize)>) -> Vec<GpuStepPermit> {
    let mut per_device: BTreeMap<usize, usize> = BTreeMap::new();
    for (device_id, n_cells) in slots {
        if let Some(limit) = gpu_concurrency_limit(n_cells) {
            per_device.entry(device_id).and_modify(|cur| *cur = (*cur).min(limit)).or_insert(limit);
        }
    }
    per_device.into_iter().map(|(device_id, limit)| acquire_gpu_permit(device_id, limit)).collect()
}

/// Writes a slice of `f32` in little-endian wire order directly into `w` with zero intermediate
/// allocation on little-endian hosts.
pub(crate) fn write_f32_le<W: Write>(w: &mut W, data: &[f32]) -> std::io::Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    #[cfg(target_endian = "little")]
    {
        w.write_all(bytemuck::cast_slice(data))
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in data {
            w.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }
}

/// Payloads at or above this byte size (4 KB) use shared-memory bulk transport when attached.
const SHM_THRESHOLD_BYTES: usize = 4096;

/// Default total backing-file size in bytes (32 MB sparse file = 16 MB per direction).
const DEFAULT_SHM_TOTAL_BYTES: usize = 32 * 1024 * 1024;
const MIN_SHM_TOTAL_BYTES: usize = 2 * 1024 * 1024;
const MAX_SHM_TOTAL_BYTES: usize = 1024 * 1024 * 1024;
const SHM_PAGE_ALIGN: usize = 4096;
const SHM_PAYLOAD_ALIGN: usize = 16;

/// Max number of recycled bulk payload `Vec<u8>` buffers kept per helper (avoids repeated OS
/// page faults for multi-MB `FIELD`/`VOLUME`/`IBMF`/`PART` replies without unbounded retention).
const BIN_POOL_MAX_BUFS: usize = 4;
const BIN_POOL_MAX_CAP: usize = 32 * 1024 * 1024;

/// Reads `OMP_LBM_SHM_MB` once (`0` disables SHM transport, default `32` MB total = 16 MB/dir).
fn shm_total_bytes_env() -> usize {
    static VAL: OnceLock<usize> = OnceLock::new();
    *VAL.get_or_init(|| match std::env::var("OMP_LBM_SHM_MB") {
        Ok(s) => match s.trim().parse::<usize>() {
            Ok(0) => 0,
            Ok(mb) => mb.saturating_mul(1024 * 1024).clamp(MIN_SHM_TOTAL_BYTES, MAX_SHM_TOTAL_BYTES),
            Err(_) => DEFAULT_SHM_TOTAL_BYTES,
        },
        Err(_) => DEFAULT_SHM_TOTAL_BYTES,
    })
}

#[inline]
const fn shm_align_up(n: usize, align: usize) -> usize {
    (n + (align - 1)) & !(align - 1)
}

mod shm_ipc {
    use super::{
        MAX_SHM_TOTAL_BYTES, MIN_SHM_TOTAL_BYTES, SHM_PAGE_ALIGN, SHM_PAYLOAD_ALIGN, SHM_THRESHOLD_BYTES, shm_align_up,
    };
    use std::fs::{File, OpenOptions};
    use std::io;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering, fence};
    use std::sync::{Arc, Mutex};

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
            // SAFETY: `fd` is an open read/write file descriptor of length >= `len`, `len > 0`.
            let ptr = unsafe {
                libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0)
            };
            if ptr.is_null() || ptr == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            Ok(RawMap { ptr: ptr.cast::<u8>(), len })
        }

        impl Drop for RawMap {
            fn drop(&mut self) {
                if !self.ptr.is_null() && self.len > 0 {
                    // SAFETY: `ptr` and `len` come from a successful `libc::mmap` call.
                    unsafe {
                        let _ = libc::munmap(self.ptr.cast::<c_void>(), self.len);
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
            let handle =
                unsafe { CreateFileMappingW(h_file, std::ptr::null_mut(), PAGE_READWRITE, hi, lo, std::ptr::null()) };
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
            Ok(RawMap { ptr: ptr.cast::<u8>(), len, handle })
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

    struct ShmMapping {
        map: os_map::RawMap,
        _file: File,
        half_bytes: usize,
        path: Mutex<Option<PathBuf>>,
    }

    // SAFETY: `ShmTx` accesses only Region A `[0 .. half_bytes)` on the `Helper` thread,
    // and `ShmRx` accesses only Region B `[half_bytes .. 2 * half_bytes)` on `omp-lbm-stdout`.
    unsafe impl Send for ShmMapping {}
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

    /// Host -> Helper Region A writer (owned exclusively by [`super::Helper`]).
    pub(super) struct ShmTx {
        mapping: Arc<ShmMapping>,
        cursor: usize,
    }

    /// Helper -> Host Region B reader (owned exclusively by the `omp-lbm-stdout` thread).
    pub(super) struct ShmRx {
        mapping: Arc<ShmMapping>,
    }

    pub(super) fn create(total_bytes: usize) -> io::Result<(ShmTx, ShmRx, PathBuf)> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let half =
            shm_align_up((total_bytes / 2).max(MIN_SHM_TOTAL_BYTES / 2), SHM_PAGE_ALIGN).min(MAX_SHM_TOTAL_BYTES / 2);
        let total = half * 2;
        let pid = std::process::id();
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("omp_lbm_shm_{pid}_{id}.bin"));
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&path)?;
        file.set_len(total as u64)?;
        let map = os_map::map_file(&file, total)?;
        let mapping = Arc::new(ShmMapping { map, _file: file, half_bytes: half, path: Mutex::new(Some(path.clone())) });
        Ok((ShmTx { mapping: mapping.clone(), cursor: 0 }, ShmRx { mapping }, path))
    }

    impl ShmTx {
        #[inline]
        pub(super) fn total_bytes(&self) -> usize {
            self.mapping.map.len
        }

        #[inline]
        pub(super) fn reset_cursor(&mut self) {
            self.cursor = 0;
        }

        #[inline]
        pub(super) fn can_ever_fit(&self, byte_len: usize) -> bool {
            byte_len >= SHM_THRESHOLD_BYTES && shm_align_up(byte_len, SHM_PAYLOAD_ALIGN) <= self.mapping.half_bytes
        }

        #[inline]
        pub(super) fn can_fit_at_cursor(&self, byte_len: usize) -> bool {
            let aligned = shm_align_up(byte_len, SHM_PAYLOAD_ALIGN);
            self.cursor.checked_add(aligned).is_some_and(|end| end <= self.mapping.half_bytes)
        }

        /// Unlinks the backing file early on Unix once both processes hold open `mmap` views,
        /// preventing leaked temp files even on abrupt `SIGKILL`.
        #[cfg(unix)]
        pub(super) fn unlink_backing_file(&self) {
            if let Ok(mut guard) = self.mapping.path.lock()
                && let Some(p) = guard.take()
            {
                let _ = std::fs::remove_file(p);
            }
        }

        /// Writes `data` in little-endian `f32` wire order into Region A at `self.cursor`.
        pub(super) fn write_f32(&mut self, data: &[f32]) -> Option<(usize, usize)> {
            let byte_len = data.len().checked_mul(4)?;
            if byte_len < SHM_THRESHOLD_BYTES {
                return None;
            }
            let aligned = shm_align_up(byte_len, SHM_PAYLOAD_ALIGN);
            let offset = self.cursor;
            let end = offset.checked_add(aligned)?;
            if end > self.mapping.half_bytes {
                return None;
            }
            // SAFETY: Region A `[0..half_bytes)` is written exclusively by `ShmTx`.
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
    }

    impl ShmRx {
        /// Copies `len` bytes from Region B `[offset .. offset + len)` into `dst`.
        pub(super) fn read_into(&self, offset: usize, len: usize, dst: &mut Vec<u8>) -> bool {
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
                // SAFETY: `abs_off + len <= 2 * half_bytes == map.len` and `omp-lbm` finished
                // writing Region B before emitting the stdout `@@OMP SHM` descriptor.
                let src = unsafe { std::slice::from_raw_parts(self.mapping.map.ptr.add(abs_off), len) };
                dst.copy_from_slice(src);
            }
            true
        }

        #[cfg(test)]
        pub(super) fn write_region_b_for_test(&self, offset: usize, bytes: &[u8]) {
            assert!(offset + bytes.len() <= self.mapping.half_bytes);
            let abs_off = self.mapping.half_bytes + offset;
            // SAFETY: test-only write into valid Region B bounds.
            let dst = unsafe { std::slice::from_raw_parts_mut(self.mapping.map.ptr.add(abs_off), bytes.len()) };
            dst.copy_from_slice(bytes);
            fence(Ordering::Release);
        }

        #[cfg(test)]
        pub(super) fn read_region_a_for_test(&self, offset: usize, len: usize) -> Vec<u8> {
            assert!(offset + len <= self.mapping.half_bytes);
            fence(Ordering::Acquire);
            // SAFETY: test-only read from valid Region A bounds.
            let src = unsafe { std::slice::from_raw_parts(self.mapping.map.ptr.add(offset), len) };
            src.to_vec()
        }
    }
}

fn take_pooled_buf(pool: &Arc<Mutex<Vec<Vec<u8>>>>, len: usize) -> Vec<u8> {
    if len == 0 {
        return Vec::new();
    }
    if let Ok(mut guard) = pool.lock()
        && let Some(mut v) = guard.pop()
    {
        v.resize(len, 0);
        return v;
    }
    vec![0u8; len]
}

fn return_pooled_buf(pool: &Arc<Mutex<Vec<Vec<u8>>>>, mut v: Vec<u8>) {
    if v.capacity() < SHM_THRESHOLD_BYTES || v.capacity() > BIN_POOL_MAX_CAP {
        return;
    }
    v.clear();
    if let Ok(mut guard) = pool.lock()
        && guard.len() < BIN_POOL_MAX_BUFS
    {
        guard.push(v);
    }
}

fn parse_shm_line(rest: &str) -> Option<(usize, usize)> {
    let mut it = rest.split_whitespace();
    if it.next()? != "SHM" {
        return None;
    }
    let off = it.next()?.parse::<usize>().ok()?;
    let len = it.next()?.parse::<usize>().ok()?;
    if it.next().is_some() {
        return None;
    }
    Some((off, len))
}

/// Wire size in bytes of one protocol command line (`line\n`) plus optional float32 binary payload.
#[inline]
fn command_wire_bytes(line: &str, payload: Option<&[f32]>) -> usize {
    line.len().saturating_add(1).saturating_add(payload.map_or(0, |p| p.len().saturating_mul(4)))
}

pub struct Helper {
    pub name: &'static str,
    child: Child,
    stdin: std::io::BufWriter<ChildStdin>,
    rx: Receiver<Msg>,
    stderr: Arc<Mutex<Vec<String>>>,
    dead: bool,
    in_flight: bool,
    pipelined: usize,
    pipelined_bytes: usize,
    gpu_slot: Option<(usize, usize)>,
    gpu_permit: Option<GpuStepPermit>,
    shm_tx: Option<shm_ipc::ShmTx>,
    shm_rx_slot: Arc<OnceLock<shm_ipc::ShmRx>>,
    /// Persistent scratch buffer for outgoing command formatting and small inline payloads.
    write_buf: Vec<u8>,
    /// Persistent scratch buffer for incoming decode helpers / recycled bulk payload pool.
    read_buf: Vec<u8>,
    bin_pool: Arc<Mutex<Vec<Vec<u8>>>>,
}

/// Strips ANSI escapes and carriage returns of an `omp-lbm` console line.
fn clean(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if c == '\u{1b}' {
            // CSI: ESC [ … final byte
            if it.peek() == Some(&'[') {
                it.next();
                for d in it.by_ref() {
                    if d.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
            continue;
        }
        if c == '\r' {
            out.clear();
            continue;
        }
        out.push(c);
    }
    out.trim_end().to_string()
}

impl Helper {
    /// Starts `omp-lbm` (or `omp-gpu lbm`), issues `HELLO`, verifies Protocol v3, and returns `(helper, hello_line)`.
    pub fn spawn_lbm() -> Result<(Helper, String), String> {
        let (path, subcmd) = resolve_lbm_cmd().ok_or_else(|| {
            let dirs: Vec<String> = lbm_search_dirs()
                .into_iter()
                .chain(gpu_search_dirs())
                .map(|d| d.display().to_string())
                .collect();
            format!(
                "the omp-lbm / omp-gpu CFD helper was not found (build it with cargo build --release -p omp-gpu, or set OMP_GPU_DIR / OMP_LBM_DIR). Searched: {}",
                dirs.join("; ")
            )
        })?;
        let mut h = Self::spawn_path("omp-lbm", &path, subcmd)?;
        let hello = h.call("HELLO", None, Duration::from_secs(60))?;
        let ver = hello.first("HELLO").map(|f| f.join(" ")).unwrap_or_default();
        if !ver.contains("proto=3") {
            return Err(format!("the omp-lbm CFD helper does not report Protocol v3 ({ver})"));
        }
        if ver.contains("shm=1") {
            let shm_bytes = shm_total_bytes_env();
            if shm_bytes > 0 {
                h.try_attach_shm(shm_bytes);
            }
        }
        Ok((h, ver))
    }

    /// Best-effort shared-memory bulk transport negotiation (`SHM_ATTACH`); silently falls back
    /// to pipe transport on any OS, sandbox, or protocol error.
    fn try_attach_shm(&mut self, total_bytes: usize) {
        let Ok((tx, rx, path)) = shm_ipc::create(total_bytes) else {
            return;
        };
        let Some(path_str) = path.to_str() else {
            return;
        };
        if path_str.contains('\n') || path_str.contains('\r') {
            return;
        }
        if self.shm_rx_slot.set(rx).is_err() {
            return;
        }
        let cmd = format!("SHM_ATTACH {} {path_str}", tx.total_bytes());
        match self.call(&cmd, None, Duration::from_secs(15)) {
            Ok(rep) if rep.first("SHM").is_some_and(|f| f.first().copied() == Some("OK")) => {
                #[cfg(unix)]
                tx.unlink_backing_file();
                self.shm_tx = Some(tx);
            }
            _ => {
                // Keep pure pipe transport; unlink temp file right away on Unix (or on Drop on Windows).
                #[cfg(unix)]
                tx.unlink_backing_file();
            }
        }
    }

    /// Whether shared-memory bulk payload transport is active for this helper.
    pub fn shm_active(&self) -> bool {
        self.shm_tx.is_some()
    }

    /// Returns a completed [`Reply`]'s bulk payload buffers back to the helper's reusable pool,
    /// avoiding repeated multi-MB heap allocations and OS page faults across steps.
    pub fn recycle_reply(&mut self, mut r: Reply) {
        if let Some(b) = r.payload.take() {
            return_pooled_buf(&self.bin_pool, b);
        }
        for b in r.more.drain(..) {
            return_pooled_buf(&self.bin_pool, b);
        }
        for (_, b) in r.ibm.drain(..) {
            return_pooled_buf(&self.bin_pool, b);
        }
        for (_, b) in r.part.drain(..) {
            return_pooled_buf(&self.bin_pool, b);
        }
    }

    /// Exposes the persistent scratch read buffer for callers decoding bulk data.
    pub fn read_buf_mut(&mut self) -> &mut Vec<u8> {
        &mut self.read_buf
    }

    fn spawn_path(name: &'static str, path: &std::path::Path, subcmd: Option<&str>) -> Result<Helper, String> {
        let mut cmd = Command::new(path);
        cmd.env_remove("OMP_GPU_MODE");
        if let Some(arg) = subcmd {
            cmd.arg(arg);
        }
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(crate::platform::CREATE_NO_WINDOW);
        }
        let mut child = cmd.spawn().map_err(|e| format!("cannot start {}: {e}", path.display()))?;
        let stdin = std::io::BufWriter::with_capacity(64 * 1024, child.stdin.take().ok_or("helper stdin")?);
        let mut out = BufReader::new(child.stdout.take().ok_or("helper stdout")?);
        let err = child.stderr.take().ok_or("helper stderr")?;
        let stderr = Arc::new(Mutex::new(Vec::<String>::new()));
        let log = stderr.clone();
        std::thread::Builder::new()
            .name("omp-lbm-stderr".into())
            .spawn(move || {
                let r = BufReader::new(err);
                for line in r.split(b'\n').map_while(Result::ok) {
                    let l = clean(&String::from_utf8_lossy(&line));
                    if l.is_empty() {
                        continue;
                    }
                    if let Ok(mut v) = log.lock() {
                        v.push(l);
                        if v.len() > 400 {
                            v.drain(..200);
                        }
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        let (tx, rx) = mpsc::channel();
        let shm_rx_slot: Arc<OnceLock<shm_ipc::ShmRx>> = Arc::new(OnceLock::new());
        let shm_rx_thread = shm_rx_slot.clone();
        let bin_pool: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::with_capacity(BIN_POOL_MAX_BUFS)));
        let bin_pool_thread = bin_pool.clone();
        std::thread::Builder::new()
            .name("omp-lbm-stdout".into())
            .spawn(move || {
                let mut line_buf = Vec::with_capacity(512);
                let mut pending_shm: Option<(usize, usize)> = None;
                loop {
                    line_buf.clear();
                    match out.read_until(b'\n', &mut line_buf) {
                        Ok(0) | Err(_) => {
                            let _ = tx.send(Msg::Eof);
                            return;
                        }
                        Ok(_) => {}
                    }
                    let Some(pos) = line_buf.windows(6).position(|w| w == b"@@OMP ") else {
                        continue;
                    };
                    let mut tail = &line_buf[pos + 6..];
                    while let Some(&b'\r' | &b'\n') = tail.last() {
                        tail = &tail[..tail.len() - 1];
                    }
                    let rest = String::from_utf8_lossy(tail).into_owned();
                    if rest.starts_with("SHM ") && !rest.starts_with("SHM OK ") {
                        match parse_shm_line(&rest) {
                            Some(desc) => {
                                pending_shm = Some(desc);
                                continue;
                            }
                            None => {
                                let _ = tx.send(Msg::Eof);
                                return;
                            }
                        }
                    }
                    // lines followed by a payload, with the token that gives its size
                    let at = if rest.starts_with("FIELD ") || rest.starts_with("IBMF ") || rest.starts_with("PART ") {
                        Some(3)
                    } else if rest.starts_with("VOLUME ") {
                        Some(4)
                    } else {
                        None
                    };
                    let bytes: usize =
                        at.and_then(|k| rest.split_whitespace().nth(k).and_then(|b| b.parse().ok())).unwrap_or(0);
                    let shm_desc = if at.is_some() { pending_shm.take() } else { None };
                    if rest.starts_with("IBMF ") || rest.starts_with("PART ") {
                        // marker forces / particle state: the line goes with its payload (also an empty one)
                        let mut data = take_pooled_buf(&bin_pool_thread, bytes);
                        if bytes > 0 {
                            let read_ok = if let Some((off, shm_len)) = shm_desc {
                                shm_len == bytes
                                    && shm_rx_thread.get().is_some_and(|r| r.read_into(off, bytes, &mut data))
                            } else {
                                out.read_exact(&mut data).is_ok()
                            };
                            if !read_ok {
                                let _ = tx.send(Msg::Eof);
                                return;
                            }
                        }
                        if tx.send(Msg::Bin(rest, data)).is_err() {
                            return;
                        }
                        continue;
                    }
                    if tx.send(Msg::Line(rest.clone())).is_err() {
                        return;
                    }
                    if bytes > 0 {
                        let mut data = take_pooled_buf(&bin_pool_thread, bytes);
                        let read_ok = if let Some((off, shm_len)) = shm_desc {
                            shm_len == bytes && shm_rx_thread.get().is_some_and(|r| r.read_into(off, bytes, &mut data))
                        } else {
                            out.read_exact(&mut data).is_ok()
                        };
                        if !read_ok {
                            let _ = tx.send(Msg::Eof);
                            return;
                        }
                        if tx.send(Msg::Bin(rest, data)).is_err() {
                            return;
                        }
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Helper {
            name,
            child,
            stdin,
            rx,
            stderr,
            dead: false,
            in_flight: false,
            pipelined: 0,
            pipelined_bytes: 0,
            gpu_slot: None,
            gpu_permit: None,
            shm_tx: None,
            shm_rx_slot,
            write_buf: Vec::with_capacity(1024),
            read_buf: Vec::with_capacity(1024),
            bin_pool,
        })
    }

    /// Registers the GPU `device_id` and grid cell count `n_cells` owned by this helper so large
    /// lattices (`> 250k` cells by default, tunable via `OMP_LBM_GPU_CONCURRENCY`) coordinate per
    /// GPU device index without thrashing VRAM/L2 bandwidth across parallel cases.
    pub fn set_gpu_slot(&mut self, device_id: usize, n_cells: usize) {
        self.gpu_slot = Some((device_id, n_cells));
    }

    /// Returns the registered `(device_id, n_cells)` GPU slot, if set via [`Helper::set_gpu_slot`].
    pub fn gpu_slot(&self) -> Option<(usize, usize)> {
        self.gpu_slot
    }

    /// Returns the registered GPU `device_id`, if set via [`Helper::set_gpu_slot`].
    pub fn gpu_device_id(&self) -> Option<usize> {
        self.gpu_slot.map(|(id, _)| id)
    }

    /// Returns the effective per-GPU concurrency limit for this helper (`None` = unlimited).
    pub fn gpu_concurrency_limit(&self) -> Option<usize> {
        self.gpu_slot.and_then(|(_, n_cells)| gpu_concurrency_limit(n_cells))
    }

    /// Whether this helper's grid qualifies for per-GPU concurrency throttling.
    pub fn throttles_gpu(&self) -> bool {
        self.gpu_concurrency_limit().is_some()
    }

    fn maybe_acquire_gpu_permit(&self, cmd: &str) -> Option<GpuStepPermit> {
        if !(cmd.starts_with("STEP ") || cmd == "START") {
            return None;
        }
        let (device_id, n_cells) = self.gpu_slot?;
        let limit = gpu_concurrency_limit(n_cells)?;
        Some(acquire_gpu_permit(device_id, limit))
    }

    /// The last lines `omp-lbm` printed (stderr of the helper).
    pub fn console_tail(&self, n: usize) -> Vec<String> {
        self.stderr.lock().map(|v| v[v.len().saturating_sub(n)..].to_vec()).unwrap_or_default()
    }

    /// Takes the `omp-lbm` console lines printed so far (for the run log).
    pub fn take_console(&self) -> Vec<String> {
        self.stderr.lock().map(|mut v| std::mem::take(&mut *v)).unwrap_or_default()
    }

    fn failure(&mut self, what: &str) -> String {
        self.dead = true;
        self.gpu_permit = None;
        let _ = self.child.kill();
        let _ = self.child.wait();
        std::thread::sleep(Duration::from_millis(50));
        let tail = self.console_tail(12);
        let errs: Vec<&String> = tail.iter().filter(|l| l.contains("Error") || l.contains("error")).collect();
        let detail = if errs.is_empty() {
            tail.join(" | ")
        } else {
            errs.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" | ")
        };
        format!("{} {what}{}", self.name, if detail.is_empty() { String::new() } else { format!(": {detail}") })
    }

    fn write_cmd(&mut self, line: &str, payload: Option<&[f32]>, flush: bool) -> Result<(), String> {
        if self.dead {
            return Err(format!("{} is not running", self.name));
        }
        if self.pipelined == 0
            && !self.in_flight
            && let Some(tx) = self.shm_tx.as_mut()
        {
            tx.reset_cursor();
        }
        let shm_desc = payload.and_then(|p| self.shm_tx.as_mut().and_then(|tx| tx.write_f32(p)));
        self.write_buf.clear();
        if let Some((off, len)) = shm_desc {
            let _ = writeln!(self.write_buf, "SHM {off} {len}");
            self.write_buf.extend_from_slice(line.as_bytes());
            self.write_buf.push(b'\n');
        } else {
            self.write_buf.extend_from_slice(line.as_bytes());
            self.write_buf.push(b'\n');
            if let Some(p) = payload
                && p.len() <= 16_384
            {
                let _ = write_f32_le(&mut self.write_buf, p);
            }
        }
        let mut ok = self.stdin.write_all(&self.write_buf).is_ok();
        if ok
            && shm_desc.is_none()
            && let Some(p) = payload
            && p.len() > 16_384
        {
            ok = write_f32_le(&mut self.stdin, p).is_ok();
        }
        if ok && flush {
            ok = self.stdin.flush().is_ok();
        }
        if !ok {
            return Err(self.failure("stopped"));
        }
        Ok(())
    }

    /// Sends a command line (and an optional float32 payload) and flushes stdin immediately.
    pub fn send(&mut self, line: &str, payload: Option<&[f32]>) -> Result<(), String> {
        self.write_cmd(line, payload, true)?;
        self.pipelined_bytes = 0;
        Ok(())
    }

    /// Queues a command line (and optional float32 payload) into the buffered stdin stream without
    /// waiting for its reply, reducing IPC roundtrips before `STEP`.
    ///
    /// Automatically flushes and drains queued replies whenever buffered pipe bytes would exceed
    /// [`PIPELINE_FLUSH_BYTES`] (32 KB) or the SHM Region A ring needs space before wrapping.
    /// Returns any replies drained during an automatic flush so callers can inspect lines such as
    /// `TWALL`.
    pub fn send_pipelined(
        &mut self,
        line: &str,
        payload: Option<&[f32]>,
        timeout: Duration,
    ) -> Result<Vec<Reply>, String> {
        if self.in_flight {
            let _ = self.recv_async_timeout(timeout)?;
        }
        let mut drained = Vec::new();
        let payload_bytes = payload.map_or(0, |p| p.len().saturating_mul(4));
        let uses_shm = self.shm_tx.as_ref().is_some_and(|tx| payload.is_some() && tx.can_ever_fit(payload_bytes));
        if uses_shm {
            let needs_drain =
                self.pipelined > 0 && self.shm_tx.as_ref().is_some_and(|tx| !tx.can_fit_at_cursor(payload_bytes));
            if needs_drain {
                drained = self.drain_pipelined(timeout)?;
            }
        }
        // When using SHM, only the compact ~24-byte `SHM <off> <len>\n` descriptor crosses the pipe.
        let wire_bytes = if uses_shm { line.len().saturating_add(32) } else { command_wire_bytes(line, payload) };
        if self.pipelined > 0 && self.pipelined_bytes.saturating_add(wire_bytes) > PIPELINE_FLUSH_BYTES {
            let more = self.drain_pipelined(timeout)?;
            drained.extend(more);
        }
        if wire_bytes >= PIPELINE_FLUSH_BYTES {
            self.write_cmd(line, payload, true)?;
            self.pipelined += 1;
            self.pipelined_bytes = 0;
            let more = self.drain_pipelined(timeout)?;
            drained.extend(more);
        } else {
            self.write_cmd(line, payload, false)?;
            self.pipelined += 1;
            self.pipelined_bytes = self.pipelined_bytes.saturating_add(wire_bytes);
        }
        Ok(drained)
    }

    /// Flushes any queued pipelined commands and drains all of their replies in order.
    pub fn drain_pipelined(&mut self, timeout: Duration) -> Result<Vec<Reply>, String> {
        if self.pipelined == 0 {
            return Ok(Vec::new());
        }
        if self.dead {
            self.pipelined = 0;
            self.pipelined_bytes = 0;
            return Err(format!("{} is not running", self.name));
        }
        if self.stdin.flush().is_err() {
            self.pipelined = 0;
            self.pipelined_bytes = 0;
            return Err(self.failure("stopped"));
        }
        self.pipelined_bytes = 0;
        let n = self.pipelined;
        self.drain_n_pipelined(n, timeout)
    }

    fn drain_n_pipelined(&mut self, n: usize, timeout: Duration) -> Result<Vec<Reply>, String> {
        let mut replies = Vec::with_capacity(n);
        let mut first_err: Option<String> = None;
        for _ in 0..n {
            self.pipelined = self.pipelined.saturating_sub(1);
            match self.reply(timeout) {
                Ok(r) => replies.push(r),
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                    if self.dead {
                        self.pipelined = 0;
                        break;
                    }
                }
            }
        }
        if let Some(err) = first_err { Err(err) } else { Ok(replies) }
    }

    /// Waits for the reply block of one command (up to `timeout`).
    pub fn reply(&mut self, timeout: Duration) -> Result<Reply, String> {
        recv_reply_from(&self.rx, self.name, timeout).map_err(|kind| match kind {
            ReplyErr::Protocol(msg) => msg,
            ReplyErr::Fatal(what) => self.failure(&what),
        })
    }

    /// Sends a command, flushes any queued pipelined commands alongside it in one write, drains
    /// the pipelined replies in order, and returns `(pipelined_replies, reply)`.
    pub fn call_draining(
        &mut self,
        line: &str,
        payload: Option<&[f32]>,
        timeout: Duration,
    ) -> Result<(Vec<Reply>, Reply), String> {
        if self.in_flight {
            let _ = self.recv_async_timeout(timeout)?;
        }
        let _gpu_permit = self.maybe_acquire_gpu_permit(line);
        self.send(line, payload)?;
        let n_pipe = self.pipelined;
        let pre_res = if n_pipe > 0 { self.drain_n_pipelined(n_pipe, timeout) } else { Ok(Vec::new()) };
        let main_res = if self.dead { Err(format!("{} is not running", self.name)) } else { self.reply(timeout) };
        self.gpu_permit = None;
        match (pre_res, main_res) {
            (Ok(pre), Ok(r)) => Ok((pre, r)),
            (Err(e), _) => Err(e),
            (Ok(_), Err(e)) => Err(e),
        }
    }

    /// Sends a command and waits for its reply. If a previous asynchronous command is still in
    /// flight or pipelined commands are queued, drains their replies first so the stdin/stdout
    /// protocol stream stays synchronized.
    pub fn call(&mut self, line: &str, payload: Option<&[f32]>, timeout: Duration) -> Result<Reply, String> {
        self.call_draining(line, payload, timeout).map(|(_, r)| r)
    }

    /// Whether an asynchronous command sent via [`Helper::send_async`] has an uncollected reply.
    pub fn is_in_flight(&self) -> bool {
        self.in_flight
    }

    /// Sends a command line asynchronously without blocking for its reply block, flushing any
    /// queued pipelined commands together with `cmd` in one stdin flush.
    ///
    /// Fails if a previous asynchronous command is still in flight so pipelined callers cannot
    /// double-send and desynchronize the `omp-lbm` stdin/stdout stream. Collect the reply with
    /// [`Helper::recv_async`], [`Helper::recv_async_timeout`], or [`Helper::recv_async_draining`].
    pub fn send_async(&mut self, cmd: &str) -> Result<(), String> {
        if self.in_flight {
            return Err(format!(
                "{}: cannot send async command while a previous async command is still in flight",
                self.name
            ));
        }
        let permit = self.maybe_acquire_gpu_permit(cmd);
        if let Err(e) = self.send(cmd, None) {
            drop(permit);
            return Err(e);
        }
        self.gpu_permit = permit;
        self.in_flight = true;
        Ok(())
    }

    /// Like [`Helper::send_async`], but assumes the caller already holds any required
    /// [`GpuStepPermit`]s for the full batch (acquired in canonical ascending `device_id` order
    /// via [`acquire_gpu_permits_ordered`]).
    pub(crate) fn send_async_with_external_permit(&mut self, cmd: &str) -> Result<(), String> {
        if self.in_flight {
            return Err(format!(
                "{}: cannot send async command while a previous async command is still in flight",
                self.name
            ));
        }
        self.send(cmd, None)?;
        self.in_flight = true;
        Ok(())
    }

    /// Collects the reply block of an in-flight asynchronous command (default 4-hour step timeout).
    pub fn recv_async(&mut self) -> Result<Reply, String> {
        self.recv_async_timeout(Duration::from_secs(4 * 3600))
    }

    /// Collects any queued pipelined replies followed by the in-flight asynchronous command reply.
    pub fn recv_async_draining(&mut self, timeout: Duration) -> Result<(Vec<Reply>, Reply), String> {
        if !self.in_flight {
            return Err(format!("{}: no async command is in flight", self.name));
        }
        self.in_flight = false;
        let n_pipe = self.pipelined;
        let pre_res = if n_pipe > 0 { self.drain_n_pipelined(n_pipe, timeout) } else { Ok(Vec::new()) };
        let main_res = if self.dead { Err(format!("{} is not running", self.name)) } else { self.reply(timeout) };
        self.gpu_permit = None;
        match (pre_res, main_res) {
            (Ok(pre), Ok(r)) => Ok((pre, r)),
            (Err(e), _) => Err(e),
            (Ok(_), Err(e)) => Err(e),
        }
    }

    /// Collects the reply block of an in-flight asynchronous command with an explicit timeout.
    pub fn recv_async_timeout(&mut self, timeout: Duration) -> Result<Reply, String> {
        self.recv_async_draining(timeout).map(|(_, r)| r)
    }

    /// Best-effort bounded drain used on `Drop` so nearly-finished pipelined/async replies complete
    /// cleanly before `QUIT` without blocking teardown indefinitely.
    fn drain_brief(&mut self, count: usize, timeout: Duration) {
        let deadline = std::time::Instant::now() + timeout;
        let mut remaining = count;
        while remaining > 0 {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return;
            }
            match self.rx.recv_timeout(left) {
                Ok(Msg::Line(l)) if l == "END" || l.starts_with("ERR ") => {
                    remaining -= 1;
                }
                Ok(Msg::Line(_)) | Ok(Msg::Bin(_, _)) => continue,
                Ok(Msg::Eof) | Err(_) => return,
            }
        }
    }
}

enum ReplyErr {
    Protocol(String),
    Fatal(String),
}

fn recv_reply_from(rx: &Receiver<Msg>, name: &str, timeout: Duration) -> Result<Reply, ReplyErr> {
    let mut r = Reply::default();
    let deadline = std::time::Instant::now() + timeout;
    loop {
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        match rx.recv_timeout(left) {
            Ok(Msg::Line(l)) => {
                if l == "END" {
                    return Ok(r);
                }
                if let Some(e) = l.strip_prefix("ERR ") {
                    return Err(ReplyErr::Protocol(format!("{name}: {e}")));
                }
                r.lines.push(l);
            }
            Ok(Msg::Bin(tag, b)) => {
                if tag.starts_with("IBMF ") {
                    r.ibm.push((tag.split_whitespace().skip(1).map(str::to_string).collect(), b));
                } else if tag.starts_with("PART ") {
                    r.part.push((tag.split_whitespace().skip(1).map(str::to_string).collect(), b));
                } else if r.payload.is_none() {
                    r.payload = Some(b);
                } else {
                    r.more.push(b);
                }
            }
            Ok(Msg::Eof) | Err(RecvTimeoutError::Disconnected) => {
                return Err(ReplyErr::Fatal("ended unexpectedly".to_string()));
            }
            Err(RecvTimeoutError::Timeout) => {
                return Err(ReplyErr::Fatal(format!("did not answer within {} s", timeout.as_secs())));
            }
        }
    }
}

impl Drop for Helper {
    fn drop(&mut self) {
        if !self.dead {
            let pending = self.pipelined + usize::from(self.in_flight);
            if pending > 0 {
                let _ = self.stdin.flush();
                self.pipelined = 0;
                self.pipelined_bytes = 0;
                self.in_flight = false;
                self.drain_brief(pending, Duration::from_millis(250));
            }
            self.gpu_permit = None;
            let _ = writeln!(self.stdin, "QUIT");
            let _ = self.stdin.flush();
            for _ in 0..20 {
                if let Ok(Some(_)) = self.child.try_wait() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// Parsed entry of `@@OMP DEVICE` from `omp-lbm` (with `runtime`/`backend` metadata).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub id: i32,
    pub mem_mb: u64,
    pub compute_units: u32,
    pub is_gpu: bool,
    pub name: String,
    pub runtime: String,
    pub backend: String,
}

fn parse_device_line(f: &[&str]) -> Option<DeviceInfo> {
    if f.len() < 5 {
        return None;
    }
    let id = f[0].parse().unwrap_or(-1);
    let mem_mb = f[1].parse().unwrap_or(0);
    let compute_units = f[2].parse().unwrap_or(0);
    let is_gpu = f[3] == "1";
    let mut runtime = String::new();
    let mut backend = String::new();
    let mut name_parts = Vec::new();
    for &tok in &f[4..] {
        if let Some(v) = tok.strip_prefix("runtime=") {
            runtime = v.to_string();
        } else if let Some(v) = tok.strip_prefix("backend=") {
            backend = v.to_string();
        } else {
            name_parts.push(tok);
        }
    }
    Some(DeviceInfo { id, mem_mb, compute_units, is_gpu, name: name_parts.join(" "), runtime, backend })
}

fn norm_dev_name(s: &str) -> String {
    let low = s.trim().to_ascii_lowercase();
    match low.rfind(" (") {
        Some(i) if low.ends_with(')') => low[..i].trim().to_string(),
        _ => low,
    }
}

/// Deduplicates physical GPUs reported under multiple runtimes/backends (e.g. `cuda` and `wgpu` aliases
/// on NVIDIA, or `vulkan` and `dx12` on Windows), preferring `cuda` over `wgpu` while keeping distinct
/// physical cards that share a backend.
pub fn deduplicate_gpus(infos: &[DeviceInfo]) -> Vec<(i32, u64)> {
    let gpus: Vec<&DeviceInfo> = infos.iter().filter(|d| d.is_gpu).collect();
    if gpus.is_empty() {
        return vec![];
    }
    let cuda_names: Vec<String> = gpus.iter().filter(|d| d.runtime == "cuda").map(|d| norm_dev_name(&d.name)).collect();
    let mut out: Vec<(i32, u64)> = vec![];
    // Track (normalized_name, runtime_or_backend) so two physical identical GPUs under one backend
    // are both kept while another backend's alias of the same physical card is dropped.
    let mut seen: Vec<(String, String)> = vec![];
    for d in &gpus {
        if d.runtime.is_empty() {
            out.push((d.id, d.mem_mb));
            continue;
        }
        let nn = norm_dev_name(&d.name);
        if d.runtime == "cuda" {
            seen.push((nn, "cuda".to_string()));
            out.push((d.id, d.mem_mb));
            continue;
        }
        if cuda_names.iter().any(|cn| cn == &nn || cn.contains(&nn) || nn.contains(cn)) {
            continue;
        }
        let bk = if d.backend.is_empty() { d.runtime.clone() } else { d.backend.clone() };
        if seen.iter().any(|(sn, sb)| sn == &nn && sb != &bk) {
            continue;
        }
        seen.push((nn, bk));
        out.push((d.id, d.mem_mb));
    }
    out
}

/// Compute devices seen by `omp-lbm` (or `omp-gpu lbm`) with parsed `runtime`/`backend` metadata.
pub fn device_infos() -> Result<Vec<DeviceInfo>, String> {
    let (path, subcmd) = resolve_lbm_cmd().ok_or_else(|| {
        let dirs: Vec<String> = lbm_search_dirs()
            .into_iter()
            .chain(gpu_search_dirs())
            .map(|d| d.display().to_string())
            .collect();
        format!(
            "the omp-lbm / omp-gpu CFD helper was not found (build it with cargo build --release -p omp-gpu, or set OMP_GPU_DIR / OMP_LBM_DIR). Searched: {}",
            dirs.join("; ")
        )
    })?;
    let mut h = Helper::spawn_path("omp-lbm", &path, subcmd)?;
    let r = h.call("DEVICES", None, Duration::from_secs(60))?;
    Ok(r.all("DEVICE").into_iter().filter_map(|f| parse_device_line(&f)).collect())
}

/// Compute devices seen by an installed helper: `(id, memory MB, is GPU, name)`.
pub fn devices() -> Result<Vec<(i32, u64, bool, String)>, String> {
    Ok(device_infos()?.into_iter().map(|d| (d.id, d.mem_mb, d.is_gpu, d.name)).collect())
}

/// Decodes a little-endian float32 payload.
pub fn f32s(b: &[u8]) -> Vec<f32> {
    let n = b.len() / 4;
    if n == 0 {
        return Vec::new();
    }
    #[cfg(target_endian = "little")]
    {
        let mut out = vec![0.0_f32; n];
        bytemuck::cast_slice_mut::<f32, u8>(&mut out).copy_from_slice(&b[..n * 4]);
        out
    }
    #[cfg(not(target_endian = "little"))]
    {
        b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_f32_le_and_f32s_roundtrip_bit_exact() {
        let input: [f32; 7] = [0.0, -0.0, 1.0, -3.25, 1.0e-30, 1.0e20, f32::MIN_POSITIVE];
        let mut buf = Vec::new();
        write_f32_le(&mut buf, &input).unwrap();
        assert_eq!(buf.len(), input.len() * 4);
        // Verify exact little-endian wire encoding against scalar to_le_bytes
        let mut expected = Vec::new();
        for v in input {
            expected.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(buf, expected);

        let decoded = f32s(&buf);
        assert_eq!(decoded.len(), input.len());
        for (a, b) in input.iter().zip(decoded.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Trailing partial bytes (<4) are ignored safely, empty slice returns empty Vec
        buf.extend_from_slice(&[0xAA, 0xBB]);
        assert_eq!(f32s(&buf).len(), input.len());
        assert!(f32s(&[]).is_empty());
        let mut empty_out = Vec::new();
        write_f32_le(&mut empty_out, &[]).unwrap();
        assert!(empty_out.is_empty());
    }

    #[test]
    fn pipelined_reply_stream_drains_in_order_and_handles_err_blocks() {
        let (tx, rx) = mpsc::channel();
        // Reply 1: POSE -> END
        tx.send(Msg::Line("END".into())).unwrap();
        // Reply 2: TWALL -> TWALL 3 128 + END
        tx.send(Msg::Line("TWALL 3 128".into())).unwrap();
        tx.send(Msg::Line("END".into())).unwrap();
        // Reply 3: PROBES -> ERR (terminates reply block without END)
        tx.send(Msg::Line("ERR bad probe".into())).unwrap();
        // Reply 4: STEP -> STEP 10 ... + END
        tx.send(Msg::Line("STEP 10 0.05 1.0".into())).unwrap();
        tx.send(Msg::Line("END".into())).unwrap();

        let timeout = Duration::from_secs(1);
        let r1 = recv_reply_from(&rx, "omp-lbm", timeout).ok().expect("r1 ok");
        assert!(r1.lines.is_empty());
        let r2 = recv_reply_from(&rx, "omp-lbm", timeout).ok().expect("r2 ok");
        assert_eq!(r2.first("TWALL"), Some(vec!["3", "128"]));
        let r3 = recv_reply_from(&rx, "omp-lbm", timeout);
        assert!(matches!(r3, Err(ReplyErr::Protocol(msg)) if msg.contains("bad probe")));
        // Stream remains synchronized for the subsequent STEP reply
        let r4 = recv_reply_from(&rx, "omp-lbm", timeout).ok().expect("r4 ok");
        assert_eq!(r4.first("STEP"), Some(vec!["10", "0.05", "1.0"]));

        // Verify wire-byte threshold accounting triggers flush on large payloads (> 32 KB)
        assert_eq!(command_wire_bytes("POSE 0", None), 7);
        let big = vec![0.0_f32; 9000];
        assert!(command_wire_bytes("IBM 0 900", Some(&big)) > PIPELINE_FLUSH_BYTES);
    }

    #[test]
    fn shm_ipc_tx_rx_roundtrip_pool_and_descriptor_parser() {
        assert_eq!(parse_shm_line("SHM 0 8192"), Some((0, 8192)));
        assert_eq!(parse_shm_line("SHM 16384 4096"), Some((16384, 4096)));
        assert_eq!(parse_shm_line("SHM OK 16777216"), None);
        assert_eq!(parse_shm_line("SHM 0"), None);
        assert_eq!(parse_shm_line("FIELD 8 8 256"), None);

        let (mut tx, rx, path) = shm_ipc::create(MIN_SHM_TOTAL_BYTES).expect("create shm");
        assert!(path.exists());

        // Below 4 KB threshold stays on pipe (`write_f32` returns None)
        assert!(tx.write_f32(&[1.0_f32; 16]).is_none());

        // Above 4 KB threshold writes into Region A and aligns cursor to 16 B
        let payload: Vec<f32> = (0..2048).map(|i| i as f32 * 0.5 - 12.0).collect();
        let (off, len) = tx.write_f32(&payload).expect("write region A");
        assert_eq!(off, 0);
        assert_eq!(len, payload.len() * 4);
        let raw_a = rx.read_region_a_for_test(off, len);
        assert_eq!(f32s(&raw_a), payload);

        // Region B Helper -> Host read into pooled buffer
        let pool = Arc::new(Mutex::new(Vec::new()));
        let mut out_bytes = Vec::new();
        write_f32_le(&mut out_bytes, &payload).unwrap();
        rx.write_region_b_for_test(64, &out_bytes);
        let mut dst = take_pooled_buf(&pool, out_bytes.len());
        assert!(rx.read_into(64, out_bytes.len(), &mut dst));
        assert_eq!(f32s(&dst), payload);
        // Recycle buffer and confirm pool reuse
        let cap_before = dst.capacity();
        return_pooled_buf(&pool, dst);
        let reused = take_pooled_buf(&pool, out_bytes.len());
        assert_eq!(reused.capacity(), cap_before);

        drop(tx);
        drop(rx);
        assert!(!path.exists());
    }
}
