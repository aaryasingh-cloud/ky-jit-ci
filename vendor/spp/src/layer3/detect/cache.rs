//! Cache detection via sysconf fallback and sysfs
//!
//! This module provides a fallback for cache detection when CPUID doesn't
//! provide the needed information, or as a secondary verification.

use libc;
use std::fs;

use super::super::CacheHierarchy;

/// The sysfs cache tree for CPU 0.
const SYSFS_CACHE_BASE: &str = "/sys/devices/system/cpu/cpu0/cache";

/// How many `index*` directories to scan. Real trees carry 1–4; 8 is slack
/// for a host that enumerates more levels than L3.
const MAX_CACHE_INDEX: usize = 8;

/// Detect cache hierarchy via sysconf with sysfs fallback
pub fn detect_cache() -> CacheHierarchy {
    // sysconf is the primary source on Linux
    let l1_size = unsafe { libc::sysconf(libc::_SC_LEVEL1_DCACHE_SIZE) }.max(0) as usize;
    let l1_assoc = unsafe { libc::sysconf(libc::_SC_LEVEL1_DCACHE_ASSOC) }.max(12) as usize;

    let l2_size = unsafe { libc::sysconf(libc::_SC_LEVEL2_CACHE_SIZE) }.max(0) as usize;
    let l2_assoc = unsafe { libc::sysconf(libc::_SC_LEVEL2_CACHE_ASSOC) }.max(16) as usize;

    let l3_size = unsafe { libc::sysconf(libc::_SC_LEVEL3_CACHE_SIZE) }.max(0) as usize;
    let l3_assoc = unsafe { libc::sysconf(libc::_SC_LEVEL3_CACHE_ASSOC) }.max(12) as usize;

    // sysfs fallback if sysconf returns 0. The entries are matched on
    // (level, type), never on the index number — see `read_sysfs_cache_size`.
    let l1_size = if l1_size > 0 {
        l1_size
    } else {
        read_sysfs_cache_size(SYSFS_CACHE_BASE, 1, Some("Data"))
    };
    let l2_size = if l2_size > 0 {
        l2_size
    } else {
        read_sysfs_cache_size(SYSFS_CACHE_BASE, 2, None)
    };
    let l3_size = if l3_size > 0 {
        l3_size
    } else {
        read_sysfs_cache_size(SYSFS_CACHE_BASE, 3, None)
    };

    CacheHierarchy {
        l1_size,
        l1_assoc,
        l2_size,
        l2_assoc,
        l3_size,
        l3_assoc,
    }
}

/// Read a cache size out of a sysfs cache tree, matching on `(level, type)`.
///
/// The `index*` directory number is **not** the cache level, so it is never
/// used to pick an entry. On this host (AMD EPYC 9V45, measured 2026-10-18):
///
/// | index | level | type | size |
/// |---|---|---|---|
/// | 0 | 1 | Data | 48K |
/// | 1 | 1 | Instruction | 32K |
/// | 2 | 2 | Unified | 1024K |
/// | 3 | 3 | Unified | 32768K |
///
/// Reading `index1` for L2 and `index2` for L3 therefore reports the L1
/// *instruction* cache as L2 and L2 as L3 — 32K and 1024K instead of 1 MiB
/// and 32 MiB. Every entry's `level` and `type` files are read instead and
/// the requested pair is matched: L1 is the **Data** cache (the one a working
/// set actually pays for — `_SC_LEVEL1_DCACHE_SIZE` is the sysconf
/// counterpart), L2 and L3 are matched on level alone because both are
/// `Unified` here.
///
/// Returns 0 when no entry matches, so a tree without the requested level
/// degrades exactly as an unreadable `size` file always did.
fn read_sysfs_cache_size(base: &str, level: usize, type_filter: Option<&str>) -> usize {
    for index in 0..MAX_CACHE_INDEX {
        let dir = format!("{}/index{}", base, index);
        let Ok(raw_level) = fs::read_to_string(format!("{}/level", dir)) else {
            continue;
        };
        let Ok(entry_level) = raw_level.trim().parse::<usize>() else {
            continue;
        };
        if entry_level != level {
            continue;
        }
        if let Some(want) = type_filter {
            let Ok(raw_type) = fs::read_to_string(format!("{}/type", dir)) else {
                continue;
            };
            if raw_type.trim() != want {
                continue;
            }
        }
        if let Ok(content) = fs::read_to_string(format!("{}/size", dir)) {
            if let Some(size) = parse_cache_size(content.trim()) {
                return size;
            }
        }
    }
    0
}

/// Parse a sysfs cache size ("48K", "1024K", "32M") into bytes.
fn parse_cache_size(s: &str) -> Option<usize> {
    if let Some(kb) = s.strip_suffix('K') {
        kb.parse::<usize>().ok().map(|n| n * 1024)
    } else if let Some(mb) = s.strip_suffix('M') {
        mb.parse::<usize>().ok().map(|n| n * 1024 * 1024)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU32, Ordering};

    /// This host's real tree, as measured 2026-10-18 — note that index1 is
    /// L1-Instruction and index2 is L2, which is exactly the mapping the old
    /// index-based reader got wrong. Each tuple is
    /// `(index, level, type, size)`.
    const HOST_ENTRIES: &[(usize, usize, &str, &str)] = &[
        (0, 1, "Data", "48K"),
        (1, 1, "Instruction", "32K"),
        (2, 2, "Unified", "1024K"),
        (3, 3, "Unified", "32768K"),
    ];

    static FIXTURE_ID: AtomicU32 = AtomicU32::new(0);

    /// A fresh directory under the system temp dir, unique per call.
    fn fresh_dir(tag: &str) -> PathBuf {
        let id = FIXTURE_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir()
            .join(format!("spp_cache_fixture_{}_{}_{}", tag, std::process::id(), id));
        std::fs::create_dir_all(&dir).expect("create the fixture root");
        dir
    }

    /// Materialize a sysfs-shaped cache tree: one `indexN/` directory per
    /// entry, each with `level`, `type` and `size` files.
    fn write_cache_tree(base: &Path, entries: &[(usize, usize, &str, &str)]) {
        for (index, level, ty, size) in entries {
            let dir = base.join(format!("index{}", index));
            std::fs::create_dir_all(&dir).expect("create the index directory");
            std::fs::write(dir.join("level"), format!("{}\n", level)).expect("write level");
            std::fs::write(dir.join("type"), format!("{}\n", ty)).expect("write type");
            std::fs::write(dir.join("size"), format!("{}\n", size)).expect("write size");
        }
    }

    fn remove_tree(base: &Path) {
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn level_and_type_matching_picks_the_right_sizes() {
        // The host tree: L1d 48K at index0, L1i 32K at index1, L2 1024K at
        // index2, L3 32768K at index3.
        let root = fresh_dir("host");
        write_cache_tree(&root, HOST_ENTRIES);
        let base = root.to_string_lossy().to_string();

        assert_eq!(read_sysfs_cache_size(&base, 1, Some("Data")), 48 * 1024);
        assert_eq!(read_sysfs_cache_size(&base, 2, None), 1024 * 1024);
        assert_eq!(read_sysfs_cache_size(&base, 3, None), 32768 * 1024);

        // The old index-based mapping is demonstrably wrong on this tree:
        // index1 is L1-Instruction (32K), not L2, and index2 is L2 (1024K),
        // not L3.
        assert_eq!(read_sysfs_cache_size(&base, 1, Some("Instruction")), 32 * 1024);
        remove_tree(&root);
    }

    #[test]
    fn the_index_number_is_irrelevant_to_the_match() {
        // The same four caches with the index order reversed: L1-Instruction
        // first, L1-Data second. A reader that trusts the index number picks
        // the wrong cache; a (level, type) reader does not.
        let root = fresh_dir("reversed");
        write_cache_tree(
            &root,
            &[
                (0, 1, "Instruction", "32K"),
                (1, 1, "Data", "48K"),
                (2, 2, "Unified", "1024K"),
                (3, 3, "Unified", "32768K"),
            ],
        );
        let base = root.to_string_lossy().to_string();

        assert_eq!(read_sysfs_cache_size(&base, 1, Some("Data")), 48 * 1024);
        assert_eq!(read_sysfs_cache_size(&base, 2, None), 1024 * 1024);
        assert_eq!(read_sysfs_cache_size(&base, 3, None), 32768 * 1024);
        remove_tree(&root);
    }

    #[test]
    fn a_level_without_the_requested_type_is_not_matched() {
        // L1 exists but only as an Instruction cache: asking for the Data
        // cache must not silently return the instruction cache's size.
        let root = fresh_dir("l1i_only");
        write_cache_tree(
            &root,
            &[(0, 1, "Instruction", "32K"), (1, 2, "Unified", "1024K")],
        );
        let base = root.to_string_lossy().to_string();

        assert_eq!(read_sysfs_cache_size(&base, 1, Some("Data")), 0);
        // Level-only matching still finds the level-2 entry.
        assert_eq!(read_sysfs_cache_size(&base, 2, None), 1024 * 1024);
        remove_tree(&root);
    }

    #[test]
    fn an_entry_without_a_usable_level_file_is_skipped() {
        // A directory carrying only `size` says nothing about which cache it
        // is, and an unparseable `level` is no better: both must be skipped
        // rather than guessed at. The decoys carry distinct sizes so a match
        // on either of them would be visible.
        let root = fresh_dir("partial");
        std::fs::create_dir_all(root.join("index0")).unwrap();
        std::fs::write(root.join("index0/size"), "99K\n").unwrap();
        std::fs::create_dir_all(root.join("index1")).unwrap();
        std::fs::write(root.join("index1/level"), "not-a-number\n").unwrap();
        std::fs::write(root.join("index1/type"), "Data\n").unwrap();
        std::fs::write(root.join("index1/size"), "98K\n").unwrap();
        write_cache_tree(&root, &[(2, 1, "Data", "48K")]);
        let base = root.to_string_lossy().to_string();

        assert_eq!(read_sysfs_cache_size(&base, 1, Some("Data")), 48 * 1024);
        assert_eq!(read_sysfs_cache_size(&base, 1, None), 48 * 1024);
        remove_tree(&root);
    }

    #[test]
    fn an_absent_level_reads_as_zero() {
        let root = fresh_dir("absent");
        let base = root.to_string_lossy().to_string();
        assert_eq!(read_sysfs_cache_size(&base, 1, Some("Data")), 0);
        assert_eq!(read_sysfs_cache_size(&base, 2, None), 0);
        assert_eq!(read_sysfs_cache_size(&base, 3, None), 0);
        remove_tree(&root);
    }

    #[test]
    fn cache_sizes_parse_from_both_suffixes() {
        assert_eq!(parse_cache_size("48K"), Some(48 * 1024));
        assert_eq!(parse_cache_size("1024K"), Some(1024 * 1024));
        assert_eq!(parse_cache_size("32M"), Some(32 * 1024 * 1024));
        assert_eq!(parse_cache_size("32768K"), Some(32768 * 1024));
        // Unknown units and junk are None, never a guessed number.
        assert_eq!(parse_cache_size("48"), None);
        assert_eq!(parse_cache_size("48G"), None);
        assert_eq!(parse_cache_size(""), None);
    }

    #[test]
    fn the_live_sysfs_fallback_agrees_with_the_detected_hierarchy() {
        // The fixed mapping on the real tree must reproduce the sizes
        // `detect_cache` reports (sysconf is the primary source and works on
        // this host, so this pins the fallback against the live hierarchy).
        let hw = super::super::HardwareModel::detect_cached();
        assert_eq!(
            read_sysfs_cache_size(SYSFS_CACHE_BASE, 1, Some("Data")),
            hw.cache.l1_size,
            "the sysfs L1-Data entry must match the detected L1 size"
        );
        assert_eq!(
            read_sysfs_cache_size(SYSFS_CACHE_BASE, 2, None),
            hw.cache.l2_size,
            "the sysfs level-2 entry must match the detected L2 size"
        );
        assert_eq!(
            read_sysfs_cache_size(SYSFS_CACHE_BASE, 3, None),
            hw.cache.l3_size,
            "the sysfs level-3 entry must match the detected L3 size"
        );
    }
}