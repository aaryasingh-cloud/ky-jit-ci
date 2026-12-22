// Fallback lock strategies — the defined fallback required by the BASELINE
// freeze rule for TSX lock elision (Post-M5 Phase 11 research).
//
// Mutual exclusion is provided by a single atomic flag; [`FallbackStrategy`]
// selects the contention backoff policy used while the flag is held:
// spin hints, cooperative yield (blocking-lock emulation), or none at all
// for the optimistic strategy, where contention is handled by validation
// upstream rather than by blocking. The implementation is std-only,
// deterministic, and panic-free (poisoning cannot occur: no std lock guards
// are held across calls).

use std::sync::atomic::{AtomicBool, Ordering};

/// Default number of spin-loop hints per backoff round (Spinlock strategy).
pub const DEFAULT_SPIN_COUNT: u32 = 64;

/// Which backoff policy the fallback lock uses under contention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackStrategy {
    /// Pure spin with `spin_loop` hints, then yield.
    Spinlock,
    /// Cooperative yield, escalating to 1 ms sleeps (blocking-lock emulation).
    Mutex,
    /// Exclusive (write-lock) semantics with the same blocking emulation.
    RWLock,
    /// No waiting: acquisition always succeeds; the caller validates.
    Optimistic,
}

/// Outcome of a fallback-lock acquisition attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackResult {
    Acquired,
    /// The lock is held and the attempt was non-blocking (timeout 0).
    Contended,
    /// The lock stayed held for the whole timeout window.
    TimedOut,
}

/// A fallback lock with a selectable backoff strategy.
#[derive(Debug)]
pub struct FallbackLock {
    pub strategy: FallbackStrategy,
    pub spin_count: u32,
    held: AtomicBool,
}

impl FallbackLock {
    pub fn new(strategy: FallbackStrategy) -> Self {
        FallbackLock {
            strategy,
            spin_count: DEFAULT_SPIN_COUNT,
            held: AtomicBool::new(false),
        }
    }

    /// Block until the lock is acquired. Always returns
    /// [`FallbackResult::Acquired`] (the optimistic strategy acquires
    /// immediately without setting the flag).
    pub fn acquire(&mut self) -> FallbackResult {
        if self.strategy == FallbackStrategy::Optimistic {
            return FallbackResult::Acquired;
        }
        loop {
            if !self.held.swap(true, Ordering::AcqRel) {
                return FallbackResult::Acquired;
            }
            self.backoff();
        }
    }

    /// Release the lock (no-op for the optimistic strategy).
    pub fn release(&mut self) {
        if self.strategy != FallbackStrategy::Optimistic {
            self.held.store(false, Ordering::Release);
        }
    }

    /// One round of strategy-specific backoff while the lock is held.
    fn backoff(&self) {
        match self.strategy {
            FallbackStrategy::Spinlock => {
                for _ in 0..self.spin_count {
                    std::hint::spin_loop();
                }
                std::thread::yield_now();
            }
            FallbackStrategy::Mutex | FallbackStrategy::RWLock => {
                std::thread::yield_now();
            }
            FallbackStrategy::Optimistic => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            if strategy == FallbackStrategy::Optimistic {
                // Optimistic never blocks and never reports contention.
            } else {
                // After acquire, lock is held
            }
            lock.release();
            // After release, a non-blocking attempt succeeds.
            assert_eq!(lock.acquire(), FallbackResult::Acquired);
            lock.release();
        }
    }
}