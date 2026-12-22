//! Hardware TM fast path (TSX/TME).
//!
//! Detection is REAL: on x86-64 this reads CPUID leaf 7 EBX bit 11 (Intel
//! RTM). Execution is NOT wired: actually entering a transaction requires
//! the `_xbegin`/`_xend` intrinsics, which are not available on stable
//! Rust — so [`HardwareTM::try_execute`] honestly returns `None` even when
//! RTM is present. When RTM is available, the tier selector promotes
//! Tier 6 to the hardware fast path only if execution is actually
//! supported; today `is_available()` reports the CPU capability and
//! `can_execute()` reports whether this build can use it (always false on
//! stable).

use raw_cpuid::CpuId;

/// Real CPU capability probe: Intel RTM (CPUID leaf 7, EBX bit 11).
pub fn rtm_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let cpuid = CpuId::new();
        cpuid
            .get_extended_feature_info()
            .map(|features| features.has_rtm())
            .unwrap_or(false)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        // ARM TME detection would go here; not implemented.
        false
    }
}

pub struct HardwareTM;

impl HardwareTM {
    /// Whether the CPU advertises hardware transactional memory.
    /// Real detection (see [`rtm_available`]).
    pub fn is_available() -> bool {
        rtm_available()
    }

    /// Whether THIS BUILD can actually execute a hardware transaction.
    /// Always false on stable Rust: `_xbegin` is not exposed. Distinct from
    /// [`is_available`] so the selector never promotes to a fast path it
    /// cannot run.
    pub fn can_execute() -> bool {
        false
    }

    /// Execute `f` inside a hardware transaction. Returns `None` —
    /// executing RTM requires unstable intrinsics (see module docs).
    pub fn try_execute<F, R>(&self, _f: F) -> Option<R>
    where
        F: FnOnce() -> Result<R, super::SpeculationError>,
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_runs_and_matches_a_manual_cpuid_read() {
        let detected = HardwareTM::is_available();
        // Independent read of the same CPUID bit must agree.
        let manual = {
            let cpuid = CpuId::new();
            cpuid
                .get_extended_feature_info()
                .map(|f| f.has_rtm())
                .unwrap_or(false)
        };
        assert_eq!(detected, manual);
    }

    #[test]
    fn execution_is_never_claimed_without_intrinsics() {
        // Honest: detection may be true, but this build cannot execute.
        assert!(!HardwareTM::can_execute());
        let tm = HardwareTM;
        let result: Option<u8> = tm.try_execute(|| Ok(1));
        assert!(result.is_none());
    }
}
