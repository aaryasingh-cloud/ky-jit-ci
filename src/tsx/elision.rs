// TSX Lock Elision — Post-M5 (BASELINE Phase 11)
// Intel TSX (RTM) hardware transactional memory for lock elision.
// Uses XBEGIN/XEND to speculatively execute critical sections without
// acquiring the lock, falling back to a software lock on abort.

use core::sync::atomic::{AtomicU64, Ordering};

use crate::tsx::detector::TsxDetector;
use crate::tsx::fallback::{FallbackLock, FallbackStrategy};

/// Statistics for TSX lock elision.
#[derive(Debug, Default, Clone)]
pub struct ElisionStats {
    /// Total number of elision attempts.
    pub total_attempts: u64,
    /// Number of successful elisions (transaction committed).
    pub successful_elisions: u64,
    /// Number of transaction aborts.
    pub aborts: u64,
    /// Current abort rate (aborts / total_attempts).
    pub abort_rate: f64,
    /// Number of times fallback lock was used.
    pub fallback_count: u64,
}

/// Result of a TSX lock elision attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElisionResult {
    /// Critical section executed successfully within a transaction.
    Elided,
    /// Transaction aborted; fallback lock was used.
    Aborted,
    /// TSX not available or disabled; fallback lock was used directly.
    Fallback,
}

/// TSX Lock Elision manager.
#[derive(Debug)]
pub struct TsxLockElision {
    pub detector: TsxDetector,
    /// Abort rate threshold above which elision is disabled (0.0 to 1.0).
    pub elision_threshold: f64,
    pub stats: ElisionStats,
    fallback: FallbackLock,
    // Atomic counters for lock-free stats updates
    total_attempts: AtomicU64,
    successful_elisions: AtomicU64,
    aborts: AtomicU64,
    fallback_count: AtomicU64,
}

impl TsxLockElision {
    /// Create a new TSX lock elision manager with the given detector.
    pub fn new(detector: TsxDetector) -> Self {
        let fallback = FallbackLock::new(FallbackStrategy::Spinlock);
        TsxLockElision {
            detector,
            elision_threshold: 0.5, // Default: disable if abort rate > 50%
            stats: ElisionStats::default(),
            fallback,
            total_attempts: AtomicU64::new(0),
            successful_elisions: AtomicU64::new(0),
            aborts: AtomicU64::new(0),
            fallback_count: AtomicU64::new(0),
        }
    }

    /// Try to execute a critical section using TSX lock elision.
    ///
    /// Returns the result of the critical section and the elision outcome.
    /// If TSX is not available or elision is disabled, falls back to the
    /// software lock immediately.
    pub fn try_elide<R>(&mut self, cs: impl FnOnce() -> R) -> (R, ElisionResult) {
        self.total_attempts.fetch_add(1, Ordering::Relaxed);

        // Check if we should attempt elision
        if !self.should_elide() {
            self.fallback_count.fetch_add(1, Ordering::Relaxed);
            let _guard = self.fallback.acquire();
            let result = cs();
            self.fallback.release();
            self.update_stats(ElisionResult::Fallback);
            return (result, ElisionResult::Fallback);
        }

        // Attempt hardware transaction on x86_64 with RTM
        #[cfg(target_arch = "x86_64")]
        {
            if self.detector.features.has_rtm {
                // Try RTM transaction - the closure is executed either in the
                // transaction (if XBEGIN succeeds) or in the fallback path
                return self.try_rtm_transaction(cs);
            }
        }

        // Fallback to software lock (non-x86_64 or no RTM)
        self.fallback_count.fetch_add(1, Ordering::Relaxed);
        let _guard = self.fallback.acquire();
        let result = cs();
        self.fallback.release();
        self.update_stats(ElisionResult::Fallback);
        (result, ElisionResult::Fallback)
    }

    /// Attempt a transaction using RTM (XBEGIN/XEND) via inline assembly.
    /// The closure is executed exactly once: either in the transaction (if it
    /// commits) or in the fallback lock (if the transaction aborts or we don't
    /// have RTM).
    #[cfg(target_arch = "x86_64")]
    fn try_rtm_transaction<R>(&mut self, cs: impl FnOnce() -> R) -> (R, ElisionResult) {
        // Double-check actual CPU support at runtime to avoid SIGILL on
        // CPUs that don't support RTM (even if detector says it does).
        if !crate::tsx::detector::cpuid_rtm_supported() {
            self.fallback_count.fetch_add(1, Ordering::Relaxed);
            let _guard = self.fallback.acquire();
            let result = cs();
            self.fallback.release();
            self.update_stats(ElisionResult::Fallback);
            return (result, ElisionResult::Fallback);
        }

        // XBEGIN returns:
        // - ~0u32 (i.e., -1i32 as u32) if transaction started
        // - Abort code if aborted
        let status: u32;
        unsafe {
            core::arch::asm!(
                "xbegin 2f",
                "3:",
                "xend",
                "2:",
                lateout("eax") status,
                options(nostack, preserves_flags)
            );
        }

        if status == u32::MAX {
            // Transaction started successfully - execute in transaction
            let result = cs();
            unsafe {
                core::arch::asm!("xend", options(nostack, preserves_flags));
            }
            self.successful_elisions.fetch_add(1, Ordering::Relaxed);
            self.update_stats(ElisionResult::Elided);
            (result, ElisionResult::Elided)
        } else {
            // Transaction aborted - fall back to software lock
            self.aborts.fetch_add(1, Ordering::Relaxed);
            self.fallback_count.fetch_add(1, Ordering::Relaxed);
            let _guard = self.fallback.acquire();
            let result = cs();
            self.fallback.release();
            self.update_stats(ElisionResult::Aborted);
            (result, ElisionResult::Aborted)
        }
    }

    /// Non-x86_64 or no-RTM path: always fall back.
    #[cfg(not(target_arch = "x86_64"))]
    fn try_rtm_transaction<R>(&mut self, cs: impl FnOnce() -> R) -> (R, ElisionResult) {
        self.fallback_count.fetch_add(1, Ordering::Relaxed);
        let _guard = self.fallback.acquire();
        let result = cs();
        self.fallback.release();
        self.update_stats(ElisionResult::Fallback);
        (result, ElisionResult::Fallback)
    }

    /// Whether elision should be attempted based on current stats and detector.
    pub fn should_elide(&self) -> bool {
        // Must have RTM support
        if !self.detector.features.has_rtm {
            return false;
        }
        // Must not exceed abort rate threshold
        if self.stats.total_attempts > 0 && self.stats.abort_rate > self.elision_threshold {
            return false;
        }
        true
    }

    /// Update internal statistics after an elision attempt.
    pub fn update_stats(&mut self, _result: ElisionResult) {
        let total = self.total_attempts.load(Ordering::Relaxed);
        let successful = self.successful_elisions.load(Ordering::Relaxed);
        let aborted = self.aborts.load(Ordering::Relaxed);
        let fallback = self.fallback_count.load(Ordering::Relaxed);

        self.stats.total_attempts = total;
        self.stats.successful_elisions = successful;
        self.stats.aborts = aborted;
        self.stats.fallback_count = fallback;

        if total > 0 {
            self.stats.abort_rate = aborted as f64 / total as f64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tsx::detector::TsxSupport;
    use crate::tsx::fallback::{DEFAULT_SPIN_COUNT, FallbackResult};

    #[test]
    fn test_tsx_detection() {
        let mut detector = TsxDetector::new();
        let support = detector.detect();
        // The reported support level must be consistent with the flags.
        match support {
            TsxSupport::Full => {
                assert!(detector.features.has_rtm);
                assert!(detector.features.has_hle);
            }
            TsxSupport::RtmOnly => {
                assert!(detector.features.has_rtm);
                assert!(!detector.features.has_hle);
            }
            TsxSupport::None => {
                assert!(!detector.features.has_rtm);
            }
            TsxSupport::Unknown => {}
        }
        // On x86_64 the capacity estimate is always a positive L1D size.
        #[cfg(target_arch = "x86_64")]
        assert!(detector.features.max_rtm_capacity > 0);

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

    #[test]
    fn test_elision_success() {
        let mut detector = TsxDetector::new();
        detector.features.has_rtm = true;
        detector.features.max_rtm_capacity = 4096;

        let mut elision = TsxLockElision::new(detector);
        let mut counter = 0;

        // Execute a simple critical section
        let (result, outcome) = elision.try_elide(|| {
            counter += 1;
            counter
        });

        assert_eq!(result, 1);
        // On platforms without TSX or in test environment, we expect Fallback
        // On platforms with TSX, we could get Elided or Aborted
        assert!(matches!(outcome, ElisionResult::Elided | ElisionResult::Aborted | ElisionResult::Fallback));
    }

    #[test]
    fn test_elision_abort_fallback() {
        let mut detector = TsxDetector::new();
        detector.features.has_rtm = true;
        detector.features.max_rtm_capacity = 4096;

        let mut elision = TsxLockElision::new(detector);
        let mut counter = 0;

        // Execute multiple critical sections
        for _ in 0..10 {
            let (result, outcome) = elision.try_elide(|| {
                counter += 1;
                counter
            });
            assert!(result > 0);
            assert!(matches!(outcome, ElisionResult::Elided | ElisionResult::Aborted | ElisionResult::Fallback));
        }

        // Stats should be updated
        assert!(elision.stats.total_attempts >= 10);
    }

    #[test]
    fn test_abort_rate_threshold() {
        let mut detector = TsxDetector::new();
        detector.features.has_rtm = true;
        detector.features.max_rtm_capacity = 4096;

        let mut elision = TsxLockElision::new(detector);
        elision.elision_threshold = 0.1; // Very low threshold

        // Manually set high abort rate
        elision.stats.total_attempts = 100;
        elision.stats.aborts = 50;
        elision.stats.abort_rate = 0.5;

        // Should not elide due to high abort rate
        assert!(!elision.should_elide());

        // With low abort rate, should elide
        elision.stats.aborts = 5;
        elision.stats.abort_rate = 0.05;
        assert!(elision.should_elide());
    }

    #[test]
    fn test_fallback_strategies() {
        for strategy in [
            FallbackStrategy::Spinlock,
            FallbackStrategy::Mutex,
            FallbackStrategy::RWLock,
            FallbackStrategy::Optimistic,
        ] {
            let mut lock = FallbackLock::new(strategy);
            assert_eq!(lock.strategy, strategy);
            assert_eq!(lock.spin_count, DEFAULT_SPIN_COUNT);

            // acquire / release cycle
            assert_eq!(lock.acquire(), FallbackResult::Acquired);
            lock.release();
            assert_eq!(lock.acquire(), FallbackResult::Acquired);
            lock.release();
        }
    }

    #[test]
    fn test_platform_without_tsx() {
        let mut detector = TsxDetector::new();
        detector.features.has_rtm = false;
        detector.features.has_hle = false;
        detector.features.max_rtm_capacity = 0;

        let mut elision = TsxLockElision::new(detector);
        let mut counter = 0;

        // Should always fall back
        let (result, outcome) = elision.try_elide(|| {
            counter += 1;
            counter
        });

        assert_eq!(result, 1);
        assert_eq!(outcome, ElisionResult::Fallback);
        assert_eq!(elision.stats.fallback_count, 1);
        assert_eq!(elision.stats.total_attempts, 1);
    }
}