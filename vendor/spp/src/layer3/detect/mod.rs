//! Hardware detection module
//!
//! Real hardware detection for Linux x86_64 using CPUID, sysfs, sysconf, DMI, and micro-benchmarks.
//! Falls back to safe defaults on any failure.

pub mod cpu;
pub mod cache;
pub mod memory;
pub mod numa;
pub mod sync;
pub mod bench;

use super::HardwareModel;

/// Main detection entry point
pub fn detect() -> crate::layer3::HardwareModel {
    crate::layer3::HardwareModel {
        cpu: cpu::detect_topology(),
        cache: cache::detect_cache(),
        simd: cpu::detect_simd(),
        memory: memory::detect_bandwidth(),
        numa: numa::detect_numa(),
        sync: sync::measure_sync_costs(),
    }
}

#[cfg(test)]
mod tests {
    //! Re-verification of `HardwareModel::detect()` against the LIVE system
    //! (audit task A.2, component 2). Only static facts are asserted — cache
    //! sizes, SIMD width, NUMA node count, core count — never the
    //! timing-based measurements (sync costs, STREAM bandwidth), which are
    //! load-sensitive and would be flaky under this machine's normal load.
    //!
    //! Detection runs once per test process through `detect_cached`'s
    //! OnceLock, so the micro-benchmarks inside `detect` are not repeated
    //! per test.

    use super::*;
    use std::fs;

    /// Parse a sysfs cache size ("48K", "1024K", "32768K") into bytes.
    fn parse_cache_size(s: &str) -> Option<usize> {
        let s = s.trim();
        if let Some(kb) = s.strip_suffix('K') {
            kb.parse::<usize>().ok().map(|n| n * 1024)
        } else if let Some(mb) = s.strip_suffix('M') {
            mb.parse::<usize>().ok().map(|n| n * 1024 * 1024)
        } else {
            None
        }
    }

    /// (level, type, size in bytes) for every cpu0 cache index in sysfs.
    fn sysfs_caches() -> Vec<(usize, String, usize)> {
        let mut out = Vec::new();
        for index in 0..8 {
            let dir = format!("/sys/devices/system/cpu/cpu0/cache/index{}", index);
            let level = fs::read_to_string(format!("{}/level", dir)).ok();
            let ty = fs::read_to_string(format!("{}/type", dir)).ok();
            let size = fs::read_to_string(format!("{}/size", dir)).ok();
            if let (Some(level), Some(ty), Some(size)) = (level, ty, size) {
                if let (Ok(level), Some(size)) = (level.trim().parse::<usize>(), parse_cache_size(&size)) {
                    out.push((level, ty.trim().to_string(), size));
                }
            }
        }
        out
    }

    /// The max SIMD width /proc/cpuinfo's flags imply: avx512f -> 512,
    /// else avx2 -> 256, else 128.
    fn cpuinfo_simd_width() -> Option<usize> {
        let cpuinfo = fs::read_to_string("/proc/cpuinfo").ok()?;
        let flags = cpuinfo
            .lines()
            .find(|l| l.starts_with("flags"))?
            .split_whitespace()
            .skip(1) // the "flags" label itself
            .collect::<Vec<_>>();
        if flags.iter().any(|f| *f == "avx512f") {
            Some(512)
        } else if flags.iter().any(|f| *f == "avx2") {
            Some(256)
        } else {
            Some(128)
        }
    }

    /// Count NUMA nodes the way `detect_numa` does: `node*` directories.
    fn sysfs_numa_node_dirs() -> usize {
        fs::read_dir("/sys/devices/system/node/")
            .map(|entries| {
                entries
                    .flatten()
                    .filter(|e| {
                        let name = e.file_name().to_string_lossy().to_string();
                        name.starts_with("node") && name[4..].chars().all(|c| c.is_ascii_digit())
                    })
                    .count()
            })
            .unwrap_or(0)
    }

    /// Node count implied by /sys/devices/system/node/online ("0" or
    /// "0-1" or "0,2").
    fn sysfs_numa_online_nodes() -> Option<usize> {
        let online = fs::read_to_string("/sys/devices/system/node/online").ok()?;
        Some(parse_cpu_list(online.trim()).len())
    }

    /// Parse a kernel CPU list ("0-7", "0-3,8-11") into its element count.
    fn parse_cpu_list(s: &str) -> Vec<usize> {
        let mut out = Vec::new();
        for range in s.split(',') {
            let parts: Vec<&str> = range.split('-').collect();
            if parts.len() == 1 {
                if let Ok(n) = parts[0].parse::<usize>() {
                    out.push(n);
                }
            } else if parts.len() == 2 {
                if let (Ok(a), Ok(b)) = (parts[0].parse::<usize>(), parts[1].parse::<usize>()) {
                    out.extend(a..=b);
                }
            }
        }
        out
    }

    #[test]
    fn detect_cached_is_a_single_stable_instance() {
        let a = HardwareModel::detect_cached();
        let b = HardwareModel::detect_cached();
        assert!(
            std::ptr::eq(a, b),
            "detect_cached must return the same OnceLock instance every call"
        );
    }

    #[test]
    fn detect_cache_sizes_match_sysfs_and_sysconf() {
        // `cache::detect_cache` reads sysconf(_SC_LEVEL*_CACHE_SIZE) with a
        // sysfs fallback. Re-verify the detected sizes against BOTH live
        // sources. Measured on this host (AMD EPYC 9V45, 2026-10-18):
        // sysfs index0 (L1 Data) 48K, index2 (L2 Unified) 1024K, index3
        // (L3 Unified) 32768K; sysconf 49152 / 1048576 / 33554432 —
        // detected matches both.
        let hw = HardwareModel::detect_cached();

        let caches = sysfs_caches();
        let l1d = caches
            .iter()
            .find(|(level, ty, _)| *level == 1 && ty == "Data")
            .map(|(_, _, size)| *size);
        let l2 = caches
            .iter()
            .find(|(level, _, _)| *level == 2)
            .map(|(_, _, size)| *size);
        let l3 = caches
            .iter()
            .find(|(level, _, _)| *level == 3)
            .map(|(_, _, size)| *size);
        assert!(l1d.is_some() && l2.is_some() && l3.is_some(), "sysfs cache entries unreadable");

        let sysconf_l1 = unsafe { libc::sysconf(libc::_SC_LEVEL1_DCACHE_SIZE) }.max(0) as usize;
        let sysconf_l2 = unsafe { libc::sysconf(libc::_SC_LEVEL2_CACHE_SIZE) }.max(0) as usize;
        let sysconf_l3 = unsafe { libc::sysconf(libc::_SC_LEVEL3_CACHE_SIZE) }.max(0) as usize;
        assert!(sysconf_l1 > 0 && sysconf_l2 > 0 && sysconf_l3 > 0, "sysconf returned no cache sizes");

        assert_eq!(hw.cache.l1_size, l1d.unwrap(), "detected L1d must match sysfs index with level 1 / type Data");
        assert_eq!(hw.cache.l2_size, l2.unwrap(), "detected L2 must match the sysfs level-2 entry");
        assert_eq!(hw.cache.l3_size, l3.unwrap(), "detected L3 must match the sysfs level-3 entry");
        assert_eq!(hw.cache.l1_size, sysconf_l1, "detected L1d must match sysconf(_SC_LEVEL1_DCACHE_SIZE)");
        assert_eq!(hw.cache.l2_size, sysconf_l2, "detected L2 must match sysconf(_SC_LEVEL2_CACHE_SIZE)");
        assert_eq!(hw.cache.l3_size, sysconf_l3, "detected L3 must match sysconf(_SC_LEVEL3_CACHE_SIZE)");
    }

    #[test]
    fn detect_simd_width_matches_proc_cpuinfo() {
        // `cpu::detect_simd` derives the width from CPUID leaf 7 (+ XGETBV
        // OS-support checks): avx512f & friends -> 512, else avx2 -> 256,
        // else 128. /proc/cpuinfo's flags are the kernel's view of the same
        // features; on this host (2026-10-18) both say AVX-512 -> 512.
        let hw = HardwareModel::detect_cached();
        let expected = cpuinfo_simd_width().expect("/proc/cpuinfo flags unreadable");
        assert_eq!(
            hw.simd.max_vector_width_bits, expected,
            "detected max SIMD width must match what /proc/cpuinfo flags imply"
        );
        // The boolean fields must be consistent with the width.
        match expected {
            512 => {
                assert!(hw.simd.avx512 && hw.simd.avx2, "width 512 requires avx512 and avx2");
            }
            256 => {
                assert!(hw.simd.avx2 && !hw.simd.avx512, "width 256 requires avx2 and not avx512");
            }
            _ => {
                assert!(!hw.simd.avx2 && !hw.simd.avx512, "width 128 requires neither avx2 nor avx512");
            }
        }
    }

    #[test]
    fn detect_numa_nodes_match_sysfs() {
        // `numa::detect_numa` counts `node*` directories under
        // /sys/devices/system/node. Re-verify against the directory count
        // and the online-node list. Measured on this host (2026-10-18):
        // one node (node0), online "0", has_cpu "0" — detected matches.
        let hw = HardwareModel::detect_cached();
        let dir_nodes = sysfs_numa_node_dirs();
        let online_nodes = sysfs_numa_online_nodes();
        assert!(dir_nodes >= 1, "no node* directories under /sys/devices/system/node");
        assert_eq!(
            hw.numa.nodes, dir_nodes,
            "detected NUMA node count must match the sysfs node* directory count"
        );
        if let Some(online) = online_nodes {
            assert_eq!(
                hw.numa.nodes, online,
                "detected NUMA node count must match /sys/devices/system/node/online"
            );
        }
        // The derived topology must be well-formed for the node count.
        assert_eq!(hw.numa.distances.len(), hw.numa.nodes, "distance matrix must be nodes x nodes");
        for row in &hw.numa.distances {
            assert_eq!(row.len(), hw.numa.nodes, "distance matrix must be square");
        }
        assert_eq!(hw.numa.node_cores.len(), hw.numa.nodes, "one CPU list per node");
    }

    #[test]
    fn detect_core_count_matches_online_cpus() {
        // `cpu::detect_topology` takes the core count from
        // sysconf(_SC_NPROCESSORS_ONLN). Re-verify against the sysfs online
        // CPU list. Measured on this host (2026-10-18): online "0-7" -> 8,
        // sysconf 8 — detected matches.
        let hw = HardwareModel::detect_cached();
        let online = fs::read_to_string("/sys/devices/system/cpu/online")
            .expect("/sys/devices/system/cpu/online unreadable");
        let online_count = parse_cpu_list(online.trim()).len();
        let sysconf_count = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) }.max(1) as usize;
        assert!(online_count >= 1, "no online CPUs in sysfs");
        assert_eq!(
            hw.cpu.total_logical_cores, online_count,
            "detected logical core count must match /sys/devices/system/cpu/online"
        );
        assert_eq!(
            hw.cpu.total_logical_cores, sysconf_count,
            "detected logical core count must match sysconf(_SC_NPROCESSORS_ONLN)"
        );
        // Static sanity of the rest of the topology record.
        assert!(hw.cpu.threads_per_core >= 1, "threads_per_core must be at least 1");
        assert!(
            hw.physical_cores() >= 1,
            "p_cores + e_cores must be at least 1"
        );
    }
}