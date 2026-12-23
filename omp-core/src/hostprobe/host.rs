//! Facts about the host machine: physical memory, graphics memory and the number of logical and performance cores.
//! The functions only read the operating system and keep no policy; `preflight` and `exec` build on them and the
//! capabilities report prints them.

use std::sync::OnceLock;

// --------------------------------------------------------------------------- memory

#[cfg(target_os = "macos")]
pub mod os_mem {
    use std::ffi::CStr;

    fn sysctl_u64(name: &CStr) -> Option<u64> {
        let mut val: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let rc = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&mut val as *mut u64).cast::<libc::c_void>(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (rc == 0 && len == std::mem::size_of::<u64>() && val > 0).then_some(val)
    }

    pub fn total_ram() -> Option<u64> {
        sysctl_u64(c"hw.memsize")
    }

    #[allow(deprecated)]
    pub fn available_ram(total: u64) -> Option<u64> {
        unsafe {
            let page_size = libc::sysconf(libc::_SC_PAGESIZE);
            if page_size <= 0 {
                return None;
            }
            let mut vm: libc::vm_statistics64 = std::mem::zeroed();
            let mut count = libc::HOST_VM_INFO64_COUNT;
            let host = libc::mach_host_self();
            let rc = libc::host_statistics64(
                host,
                libc::HOST_VM_INFO64,
                (&mut vm as *mut libc::vm_statistics64).cast::<libc::integer_t>(),
                &mut count,
            );
            if rc == libc::KERN_SUCCESS {
                let avail_pages = (vm.free_count as u64)
                    .saturating_add(vm.inactive_count as u64)
                    .saturating_add(vm.purgeable_count as u64);
                Some(avail_pages.saturating_mul(page_size as u64).min(total))
            } else {
                None
            }
        }
    }
}

#[cfg(target_os = "linux")]
pub mod os_mem {
    fn parse_proc_meminfo() -> Option<(u64, u64)> {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let mut total_kb: Option<u64> = None;
        let mut avail_kb: Option<u64> = None;
        let mut free_kb: u64 = 0;
        let mut buffers_kb: u64 = 0;
        let mut cached_kb: u64 = 0;
        for line in text.lines() {
            let Some((key, rest)) = line.split_once(':') else { continue };
            let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) else {
                continue;
            };
            match key.trim() {
                "MemTotal" => total_kb = Some(kb),
                "MemAvailable" => avail_kb = Some(kb),
                "MemFree" => free_kb = kb,
                "Buffers" => buffers_kb = kb,
                "Cached" => cached_kb = kb,
                _ => {}
            }
        }
        let total = total_kb?.saturating_mul(1024);
        let avail = avail_kb
            .unwrap_or_else(|| free_kb.saturating_add(buffers_kb).saturating_add(cached_kb))
            .saturating_mul(1024)
            .min(total);
        (total > 0).then_some((total, avail))
    }

    pub fn total_ram() -> Option<u64> {
        if let Some((t, _)) = parse_proc_meminfo() {
            return Some(t);
        }
        unsafe {
            let pages = libc::sysconf(libc::_SC_PHYS_PAGES);
            let page_size = libc::sysconf(libc::_SC_PAGESIZE);
            (pages > 0 && page_size > 0).then(|| (pages as u64).saturating_mul(page_size as u64))
        }
    }

    pub fn available_ram(total: u64) -> Option<u64> {
        if let Some((_, a)) = parse_proc_meminfo() {
            return Some(a.min(total));
        }
        unsafe {
            let pages = libc::sysconf(libc::_SC_AVPHYS_PAGES);
            let page_size = libc::sysconf(libc::_SC_PAGESIZE);
            (pages > 0 && page_size > 0).then(|| (pages as u64).saturating_mul(page_size as u64).min(total))
        }
    }
}

#[cfg(target_os = "windows")]
pub mod os_mem {
    #[repr(C)]
    #[allow(non_snake_case)]
    struct MemoryStatusEx {
        dwLength: u32,
        dwMemoryLoad: u32,
        ullTotalPhys: u64,
        ullAvailPhys: u64,
        ullTotalPageFile: u64,
        ullAvailPageFile: u64,
        ullTotalVirtual: u64,
        ullAvailVirtual: u64,
        ullAvailExtendedVirtual: u64,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lpBuffer: *mut MemoryStatusEx) -> i32;
    }

    fn query() -> Option<(u64, u64)> {
        let mut st = MemoryStatusEx {
            dwLength: std::mem::size_of::<MemoryStatusEx>() as u32,
            dwMemoryLoad: 0,
            ullTotalPhys: 0,
            ullAvailPhys: 0,
            ullTotalPageFile: 0,
            ullAvailPageFile: 0,
            ullTotalVirtual: 0,
            ullAvailVirtual: 0,
            ullAvailExtendedVirtual: 0,
        };
        let ok = unsafe { GlobalMemoryStatusEx(&mut st) };
        (ok != 0 && st.ullTotalPhys > 0).then_some((st.ullTotalPhys, st.ullAvailPhys.min(st.ullTotalPhys)))
    }

    pub fn total_ram() -> Option<u64> {
        query().map(|(t, _)| t)
    }

    pub fn available_ram(total: u64) -> Option<u64> {
        query().map(|(_, a)| a.min(total))
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
pub mod os_mem {
    pub fn total_ram() -> Option<u64> {
        #[cfg(unix)]
        {
            unsafe {
                let pages = libc::sysconf(libc::_SC_PHYS_PAGES);
                let page_size = libc::sysconf(libc::_SC_PAGESIZE);
                (pages > 0 && page_size > 0).then(|| (pages as u64).saturating_mul(page_size as u64))
            }
        }
        #[cfg(not(unix))]
        {
            None
        }
    }

    pub fn available_ram(total: u64) -> Option<u64> {
        Some((total as f64 * 0.65) as u64)
    }
}

// --------------------------------------------------------------------------- graphics memory

/// Largest `mem_info_vram_total` of the DRM devices (Linux), in bytes.
#[cfg(target_os = "linux")]
pub fn linux_drm_vram_bytes() -> Option<u64> {
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    let mut best: Option<u64> = None;
    for entry in entries.flatten() {
        let p = entry.path().join("device/mem_info_vram_total");
        if let Ok(text) = std::fs::read_to_string(p)
            && let Ok(bytes) = text.trim().parse::<u64>()
            && bytes > 0
        {
            best = Some(best.map_or(bytes, |prev| prev.max(bytes)));
        }
    }
    best
}

// --------------------------------------------------------------------------- cores

pub fn logical_cores() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).max(1))
}

pub fn hw_performance_cores() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            let mut v: i32 = 0;
            let mut sz = std::mem::size_of::<i32>();
            // SAFETY: reads one i32 sysctl value into a local of the passed size.
            let r = unsafe {
                libc::sysctlbyname(
                    c"hw.perflevel0.physicalcpu".as_ptr(),
                    &mut v as *mut i32 as *mut libc::c_void,
                    &mut sz,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if r == 0 && v > 0 {
                return v as usize;
            }
        }
        #[cfg(target_os = "linux")]
        {
            if let Some(n) = linux_performance_cores() {
                return n;
            }
        }
        #[cfg(target_os = "windows")]
        {
            if let Some(n) = windows_performance_cores() {
                return n;
            }
        }
        logical_cores()
    })
}

#[cfg(target_os = "linux")]
fn parse_linux_cpulist(spec: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in spec.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                for id in lo..=hi {
                    out.push(id);
                }
            }
        } else if let Ok(id) = part.parse::<usize>() {
            out.push(id);
        }
    }
    out
}

#[cfg(target_os = "linux")]
fn linux_physical_core_key(cpu: usize) -> (usize, usize) {
    let base = format!("/sys/devices/system/cpu/cpu{cpu}/topology");
    let pkg = std::fs::read_to_string(format!("{base}/physical_package_id"))
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(0);
    let core = std::fs::read_to_string(format!("{base}/core_id"))
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(cpu);
    (pkg, core)
}

#[cfg(target_os = "linux")]
fn linux_performance_cores() -> Option<usize> {
    use std::collections::BTreeSet;
    // Intel hybrid CPUs expose the P-core PMU cpulist at cpu_core/cpus.
    if let Ok(spec) = std::fs::read_to_string("/sys/devices/system/cpu/cpu_core/cpus") {
        let cpus = parse_linux_cpulist(&spec);
        if !cpus.is_empty() {
            let cores: BTreeSet<_> = cpus.into_iter().map(linux_physical_core_key).collect();
            if !cores.is_empty() {
                return Some(cores.len());
            }
        }
    }
    // ARM big.LITTLE and other heterogeneous SoCs expose per-CPU scheduler cpu_capacity.
    let entries = std::fs::read_dir("/sys/devices/system/cpu").ok()?;
    let mut caps: Vec<(usize, u64)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else { continue };
        let Some(rest) = s.strip_prefix("cpu") else { continue };
        let Ok(cpu) = rest.parse::<usize>() else { continue };
        if let Ok(cap_s) = std::fs::read_to_string(entry.path().join("cpu_capacity"))
            && let Ok(cap) = cap_s.trim().parse::<u64>()
        {
            caps.push((cpu, cap));
        }
    }
    if caps.is_empty() {
        return None;
    }
    let min_cap = caps.iter().map(|&(_, c)| c).min()?;
    let max_cap = caps.iter().map(|&(_, c)| c).max()?;
    if max_cap > min_cap {
        let p_cores: BTreeSet<_> =
            caps.into_iter().filter(|&(_, c)| c == max_cap).map(|(cpu, _)| linux_physical_core_key(cpu)).collect();
        if !p_cores.is_empty() {
            return Some(p_cores.len());
        }
    }
    let all_cores: BTreeSet<_> = caps.into_iter().map(|(cpu, _)| linux_physical_core_key(cpu)).collect();
    (!all_cores.is_empty()).then_some(all_cores.len())
}

#[cfg(target_os = "windows")]
fn windows_performance_cores() -> Option<usize> {
    const RELATION_PROCESSOR_CORE: u32 = 0;
    #[link(name = "kernel32")]
    // SAFETY: Win32 ABI declaration for `kernel32!GetLogicalProcessorInformationEx`.
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship_type: u32,
            buffer: *mut u8,
            returned_length: *mut u32,
        ) -> i32;
    }
    let mut len: u32 = 0;
    // SAFETY: passing null queries the required buffer size into `len`.
    unsafe {
        GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len);
    }
    if len == 0 {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    // SAFETY: `buf` has capacity `len` bytes matching the queried buffer size.
    let ok = unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr(), &mut len) };
    if ok == 0 {
        return None;
    }
    let valid_len = (len as usize).min(buf.len());
    let mut offset = 0usize;
    let mut classes = Vec::new();
    while offset + 8 <= valid_len {
        let rel = u32::from_ne_bytes([buf[offset], buf[offset + 1], buf[offset + 2], buf[offset + 3]]);
        let size = u32::from_ne_bytes([buf[offset + 4], buf[offset + 5], buf[offset + 6], buf[offset + 7]]) as usize;
        if size < 8 || offset + size > valid_len {
            break;
        }
        // SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX: header (8 B), then PROCESSOR_RELATIONSHIP where
        // Flags is at offset 8 and EfficiencyClass is at offset 9 (identical on x64/ARM64/x86).
        if rel == RELATION_PROCESSOR_CORE && size >= 32 {
            classes.push(buf[offset + 9]);
        }
        offset += size;
    }
    if classes.is_empty() {
        return None;
    }
    let max_cls = *classes.iter().max()?;
    let min_cls = *classes.iter().min()?;
    let count = if max_cls > min_cls { classes.iter().filter(|&&c| c == max_cls).count() } else { classes.len() };
    (count > 0).then_some(count)
}


// --------------------------------------------------------------------------- names

/// Marketing name of the processor, when the operating system gives one.
#[allow(unreachable_code)]
pub fn cpu_brand() -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        return sysctl_string(c"machdep.cpu.brand_string");
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
        for line in text.lines() {
            if let Some((k, v)) = line.split_once(':')
                && matches!(k.trim(), "model name" | "Model" | "Hardware")
                && !v.trim().is_empty()
            {
                return Some(v.trim().to_string());
            }
        }
        return None;
    }
    #[cfg(target_os = "windows")]
    {
        return std::env::var("PROCESSOR_IDENTIFIER").ok().filter(|s| !s.is_empty());
    }
    None
}

/// Version of the operating system (`26.5` on macOS, `PRETTY_NAME` of `os-release` on Linux); `None` when unknown.
#[allow(unreachable_code)]
pub fn os_version() -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        return sysctl_string(c"kern.osproductversion");
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/etc/os-release").ok()?;
        return text
            .lines()
            .find_map(|l| l.strip_prefix("PRETTY_NAME="))
            .map(|v| v.trim().trim_matches('"').to_string())
            .filter(|v| !v.is_empty());
    }
    None
}

#[cfg(target_os = "macos")]
fn sysctl_string(name: &std::ffi::CStr) -> Option<String> {
    let mut len: usize = 0;
    // SAFETY: a null buffer asks for the size of the value.
    let rc = unsafe { libc::sysctlbyname(name.as_ptr(), std::ptr::null_mut(), &mut len, std::ptr::null_mut(), 0) };
    if rc != 0 || len == 0 {
        return None;
    }
    let mut buf = vec![0u8; len];
    // SAFETY: `buf` holds `len` bytes, the size the first call reported.
    let rc = unsafe {
        libc::sysctlbyname(name.as_ptr(), buf.as_mut_ptr().cast::<libc::c_void>(), &mut len, std::ptr::null_mut(), 0)
    };
    if rc != 0 {
        return None;
    }
    buf.truncate(len);
    while buf.last() == Some(&0) {
        buf.pop();
    }
    String::from_utf8(buf).ok().filter(|s| !s.is_empty())
}
