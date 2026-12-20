use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct UmaStats {
    pub total_bytes: u64,
    pub wired_bytes: u64,
    pub active_bytes: u64,
    pub inactive_bytes: u64,
    pub compressed_bytes: u64,
    pub free_bytes: u64,
    pub used_bytes: u64,
    pub metal_wired_limit_bytes: u64,
}

impl UmaStats {
    pub fn used_pct(&self) -> f64 {
        if self.total_bytes == 0 {
            0.0
        } else {
            ((self.used_bytes as f64 / self.total_bytes as f64) * 100.0).clamp(0.0, 100.0)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn compute_uma_stats(
    total_bytes: u64,
    wired_limit_mb: u64,
    page_size: u64,
    wired_pages: u64,
    active_pages: u64,
    inactive_pages: u64,
    compressed_pages: u64,
    free_pages: u64,
) -> UmaStats {
    let wired_bytes = wired_pages.saturating_mul(page_size);
    let active_bytes = active_pages.saturating_mul(page_size);
    let inactive_bytes = inactive_pages.saturating_mul(page_size);
    let compressed_bytes = compressed_pages.saturating_mul(page_size);
    let free_bytes = free_pages.saturating_mul(page_size);
    let used_bytes = wired_bytes
        .saturating_add(active_bytes)
        .saturating_add(compressed_bytes)
        .min(total_bytes);
    let metal_wired_limit_bytes = if wired_limit_mb > 0 {
        wired_limit_mb.saturating_mul(1024 * 1024)
    } else {
        ((total_bytes as u128 * 3) / 4) as u64
    };

    UmaStats {
        total_bytes,
        wired_bytes,
        active_bytes,
        inactive_bytes,
        compressed_bytes,
        free_bytes,
        used_bytes,
        metal_wired_limit_bytes,
    }
}

#[cfg(target_os = "macos")]
fn sysctl_u64(name: &std::ffi::CStr) -> Option<u64> {
    let mut val: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&raw mut val).cast::<libc::c_void>(),
            &raw mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && size == std::mem::size_of::<u64>() {
        Some(val)
    } else if rc == 0 && size == std::mem::size_of::<u32>() {
        // Fallback if kernel returns 32-bit int
        let mut val32: u32 = 0;
        let mut size32 = std::mem::size_of::<u32>();
        let rc32 = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&raw mut val32).cast::<libc::c_void>(),
                &raw mut size32,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc32 == 0 {
            Some(u64::from(val32))
        } else {
            None
        }
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
pub fn probe_uma() -> Option<UmaStats> {
    let total_bytes = sysctl_u64(c"hw.memsize")?;
    if total_bytes == 0 {
        return None;
    }
    let wired_limit_mb = sysctl_u64(c"iogpu.wired_limit_mb").unwrap_or(0);

    let raw_page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page_size = if raw_page > 0 { raw_page as u64 } else { 16384 };

    let mut vm_stat: libc::vm_statistics64_data_t = unsafe { std::mem::zeroed() };
    let mut count = (std::mem::size_of::<libc::vm_statistics64_data_t>()
        / std::mem::size_of::<libc::integer_t>())
        as libc::mach_msg_type_number_t;

    extern "C" {
        fn mach_port_deallocate(
            task: libc::mach_port_t,
            name: libc::mach_port_t,
        ) -> libc::kern_return_t;
    }

    #[allow(deprecated)]
    let host = unsafe { libc::mach_host_self() };
    let kr = unsafe {
        libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            (&raw mut vm_stat).cast::<libc::integer_t>(),
            &raw mut count,
        )
    };
    #[allow(deprecated)]
    unsafe {
        let _ = mach_port_deallocate(libc::mach_task_self(), host);
    }
    if kr != libc::KERN_SUCCESS {
        return None;
    }

    Some(compute_uma_stats(
        total_bytes,
        wired_limit_mb,
        page_size,
        u64::from(vm_stat.wire_count),
        u64::from(vm_stat.active_count),
        u64::from(vm_stat.inactive_count),
        u64::from(vm_stat.compressor_page_count),
        u64::from(vm_stat.free_count),
    ))
}

#[cfg(not(target_os = "macos"))]
pub fn probe_uma() -> Option<UmaStats> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_uma_stats_and_fallback_wired_limit() {
        let gib = 1024_u64 * 1024 * 1024;
        let total = 128 * gib;
        let page = 16384_u64;
        let s = compute_uma_stats(
            total,
            0,
            page,
            10 * gib / page,
            20 * gib / page,
            5 * gib / page,
            2 * gib / page,
            91 * gib / page,
        );
        assert_eq!(s.total_bytes, total);
        assert_eq!(s.metal_wired_limit_bytes, 96 * gib);
        assert_eq!(s.used_bytes, 32 * gib);
        assert!((s.used_pct() - 25.0).abs() < 1e-6);

        let s_explicit = compute_uma_stats(total, 100 * 1024, page, 0, 0, 0, 0, 0);
        assert_eq!(s_explicit.metal_wired_limit_bytes, 100 * gib);
        assert_eq!(s_explicit.used_pct(), 0.0);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_probe_uma_live() {
        let s = probe_uma().expect("live macOS UMA probe should succeed");
        assert!(s.total_bytes > 0);
        assert!(s.metal_wired_limit_bytes > 0);
        assert!(s.used_bytes <= s.total_bytes);
        let pct = s.used_pct();
        assert!((0.0..=100.0).contains(&pct));
    }
}
