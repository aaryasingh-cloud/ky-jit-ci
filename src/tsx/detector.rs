// TSX capability detection — Post-M5 (BASELINE Phase 11) optional research.
//
// Detection is a pure CPUID query: no transactional instruction is executed
// here, so this code cannot fault on any x86_64 CPU. RTM is
// CPUID.(EAX=7,ECX=0):EBX[11] and HLE is EBX[4]; the vendor string comes from
// leaf 0, and the RTM write-set capacity is estimated from the L1 data cache
// (CPUID leaf 4) because RTM capacity is L1-sized on current hardware.

/// Conservative capacity estimate when CPUID leaf 4 yields no L1D entry.
pub const DEFAULT_RTM_CAPACITY_BYTES: usize = 4 * 1024;
/// Upper bound for the capacity estimate (RTM never exceeds L1, 32–64 KiB).
pub const MAX_RTM_CAPACITY_BYTES: usize = 64 * 1024;

/// CPU vendor, from the CPUID leaf-0 brand string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuVendor {
    Intel,
    AMD,
    Other,
}

/// Overall TSX support level reported by [`TsxDetector::detect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TsxSupport {
    /// Both RTM and HLE present.
    Full,
    /// RTM only (HLE absent — e.g. AMD, which removed HLE).
    RtmOnly,
    /// No TSX at all (or a non-x86 architecture, where x86 TSX cannot exist).
    None,
    /// Reserved: detection could not be performed.
    Unknown,
}

/// Raw CPU feature flags relevant to lock elision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuFeatures {
    /// CPUID.7.0:EBX[11] — RTM (XBEGIN/XEND) available.
    pub has_rtm: bool,
    /// CPUID.7.0:EBX[4] — HLE (XACQUIRE/XRELEASE prefixes) available.
    pub has_hle: bool,
    /// Estimated max transactional write-set size in bytes (L1D size).
    pub max_rtm_capacity: usize,
    pub vendor: CpuVendor,
}

/// Detects TSX support on the current platform.
#[derive(Debug, Clone)]
pub struct TsxDetector {
    pub features: CpuFeatures,
}

impl Default for TsxDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl TsxDetector {
    /// A detector with no features set; call [`TsxDetector::detect`] to
    /// populate `features` from the hardware.
    pub fn new() -> Self {
        TsxDetector {
            features: CpuFeatures {
                has_rtm: false,
                has_hle: false,
                max_rtm_capacity: 0,
                vendor: CpuVendor::Other,
            },
        }
    }

    /// Query the CPU and fill in `features`. Returns the overall support
    /// level. Safe on every platform: on non-x86_64 there is definitively no
    /// x86 TSX, so `None` is reported.
    pub fn detect(&mut self) -> TsxSupport {
        #[cfg(target_arch = "x86_64")]
        {
            self.features.vendor = cpuid_vendor();
            let (rtm, hle) = cpuid_tsx_bits();
            self.features.has_rtm = rtm;
            self.features.has_hle = hle;
            self.features.max_rtm_capacity = cpuid_l1d_bytes();
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            self.features.has_rtm = false;
            self.features.has_hle = false;
            self.features.max_rtm_capacity = 0;
            self.features.vendor = CpuVendor::Other;
        }
        match (self.features.has_rtm, self.features.has_hle) {
            (true, true) => TsxSupport::Full,
            (true, false) => TsxSupport::RtmOnly,
            (false, _) => TsxSupport::None,
        }
    }

    /// Whether a critical section touching `lock_size` bytes may be elided:
    /// requires RTM and a write-set that fits the estimated capacity.
    pub fn can_elide(&self, lock_size: usize) -> bool {
        self.features.has_rtm && lock_size <= self.features.max_rtm_capacity
    }
}

// --- CPUID helpers (pure queries, safe on every x86_64 CPU) ----------------

#[cfg(target_arch = "x86_64")]
fn cpuid_vendor() -> CpuVendor {
    use core::arch::x86_64::__cpuid_count;
    let r = __cpuid_count(0, 0);
    // The 12-byte vendor string is returned in EBX, EDX, ECX.
    let mut b = [0u8; 12];
    b[0..4].copy_from_slice(&r.ebx.to_le_bytes());
    b[4..8].copy_from_slice(&r.edx.to_le_bytes());
    b[8..12].copy_from_slice(&r.ecx.to_le_bytes());
    match &b {
        b"GenuineIntel" => CpuVendor::Intel,
        b"AuthenticAMD" => CpuVendor::AMD,
        _ => CpuVendor::Other,
    }
}

/// (has_rtm, has_hle) from CPUID leaf 7 subleaf 0, EBX bits 11 and 4.
#[cfg(target_arch = "x86_64")]
fn cpuid_tsx_bits() -> (bool, bool) {
    use core::arch::x86_64::__cpuid_count;
    let max_leaf = __cpuid_count(0, 0).eax;
    if max_leaf < 7 {
        return (false, false);
    }
    let r = __cpuid_count(7, 0);
    ((r.ebx & (1 << 11)) != 0, (r.ebx & (1 << 4)) != 0)
}

/// Whether the CPUID RTM bit is set — the gate for executing XBEGIN.
#[cfg(target_arch = "x86_64")]
pub(crate) fn cpuid_rtm_supported() -> bool {
    cpuid_tsx_bits().0
}

/// L1 data-cache size in bytes from CPUID leaf 4 (RTM capacity estimate),
/// falling back to [`DEFAULT_RTM_CAPACITY_BYTES`].
#[cfg(target_arch = "x86_64")]
fn cpuid_l1d_bytes() -> usize {
    use core::arch::x86_64::__cpuid_count;
    for sub in 0..16u32 {
        let r = __cpuid_count(4, sub);
        let cache_type = r.eax & 0x1F;
        if cache_type == 0 {
            break; // no more caches in this leaf
        }
        let level = (r.eax >> 5) & 0x7;
        if cache_type == 1 && level == 1 {
            // type 1 = data cache, level 1 = L1D
            let line = ((r.ebx & 0xFFF) as usize) + 1;
            let partitions = (((r.ebx >> 12) & 0x3FF) as usize) + 1;
            let ways = (((r.ebx >> 22) & 0x3FF) as usize) + 1;
            let sets = (r.ecx as usize) + 1;
            let size = ways * partitions * line * sets;
            if size > 0 {
                return size.min(MAX_RTM_CAPACITY_BYTES);
            }
        }
    }
    DEFAULT_RTM_CAPACITY_BYTES
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tsx_detection() {
        let mut d = TsxDetector::new();
        let support = d.detect();
        // The reported support level must be consistent with the flags.
        match support {
            TsxSupport::Full => {
                assert!(d.features.has_rtm);
                assert!(d.features.has_hle);
            }
            TsxSupport::RtmOnly => {
                assert!(d.features.has_rtm);
                assert!(!d.features.has_hle);
            }
            TsxSupport::None => {
                assert!(!d.features.has_rtm);
            }
            TsxSupport::Unknown => {}
        }
        // On x86_64 the capacity estimate is always a positive L1D size.
        #[cfg(target_arch = "x86_64")]
        assert!(d.features.max_rtm_capacity > 0);

        // can_elide is gated on RTM and on the capacity estimate.
        let mut d2 = TsxDetector::new();
        d2.features.has_rtm = true;
        d2.features.max_rtm_capacity = 4096;
        assert!(d2.can_elide(0));
        assert!(d2.can_elide(64));
        assert!(d2.can_elide(4096));
        assert!(!d2.can_elide(4097));

        // Without RTM nothing may be elided, regardless of capacity.
        let mut d3 = TsxDetector::new();
        d3.features.has_rtm = false;
        d3.features.max_rtm_capacity = 4096;
        assert!(!d3.can_elide(0));
        assert!(!d3.can_elide(64));
    }
}
