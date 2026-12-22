// STM Runtime — Software Transactional Memory runtime for memory management.
// Post-M5 (BASELINE Phase 11) optional research.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::tsx::transaction::{Transaction, TransactionId, TxResult, TxStatus, AbortReason};
use crate::tsx::memory::{TransactionalMemory, MemoryLocation};

/// Configuration for the STM runtime.
#[derive(Debug, Clone)]
pub struct StmConfig {
    /// Maximum number of retries before giving up on a transaction.
    pub max_retries: u32,
    /// Validation mode for transaction commit.
    pub validation_mode: ValidationMode,
    /// Conflict detection strategy.
    pub conflict_detection: ConflictDetection,
}

impl Default for StmConfig {
    fn default() -> Self {
        StmConfig {
            max_retries: 10,
            validation_mode: ValidationMode::Optimistic,
            conflict_detection: ConflictDetection::Lazy,
        }
    }
}

/// Validation mode for transaction commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValidationMode {
    /// Optimistic validation: validate at commit time.
    Optimistic,
    /// Pessimistic validation: validate on each read/write.
    Pessimistic,
    /// Hybrid: optimistic for reads, pessimistic for writes.
    Hybrid,
}

/// Conflict detection strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConflictDetection {
    /// Eager conflict detection: detect conflicts immediately on write.
    Eager,
    /// Lazy conflict detection: detect conflicts at validation/commit time.
    Lazy,
}

/// Statistics for the STM runtime.
#[derive(Debug, Default, Clone)]
pub struct StmStats {
    /// Number of successfully committed transactions.
    pub committed: u64,
    /// Number of aborted transactions.
    pub aborted: u64,
    /// Number of transaction retries.
    pub retries: u64,
    /// Number of conflicts detected.
    pub conflicts: u64,
}

/// STM Runtime managing transactions and memory.
pub struct StmRuntime {
    pub config: StmConfig,
    pub version_clock: AtomicU64,
    pub active_transactions: HashMap<TransactionId, Transaction>,
    pub memory: TransactionalMemory,
    pub stats: StmStats,
}

impl StmRuntime {
    /// Create a new STM runtime with the given configuration.
    pub fn new(config: StmConfig) -> Self {
        StmRuntime {
            config,
            version_clock: AtomicU64::new(1),
            active_transactions: HashMap::new(),
            memory: TransactionalMemory::new(),
            stats: StmStats::default(),
        }
    }

    /// Begin a new transaction.
    pub fn begin_transaction(&self) -> Transaction {
        let start_version = self.version_clock.load(Ordering::Acquire);
        let id = TransactionId(start_version);
        Transaction::new(id, start_version)
    }

    /// Commit a transaction.
    pub fn commit(&mut self, mut tx: Transaction) -> TxResult {
        // Validate the transaction
        if let Err(reason) = tx.validate(self) {
            self.stats.aborted += 1;
            tx.status = TxStatus::Aborted;
            return TxResult::Aborted { reason };
        }

        // Check for conflicts based on conflict detection mode
        match self.config.conflict_detection {
            ConflictDetection::Eager => {
                // Check write-set against other active transactions
                for (loc, _) in &tx.write_set {
                    for (_, other_tx) in &self.active_transactions {
                        if other_tx.id != tx.id {
                            if other_tx.read_set.contains(loc) || other_tx.write_set.contains_key(loc) {
                                self.stats.conflicts += 1;
                                self.stats.aborted += 1;
                                tx.status = TxStatus::Aborted;
                                return TxResult::Conflict;
                            }
                        }
                    }
                }
            }
            ConflictDetection::Lazy => {
                // Conflicts checked at validation time (already done above)
            }
        }

        // Apply writes to memory
        let commit_version = self.version_clock.fetch_add(1, Ordering::AcqRel) + 1;
        for (loc, data) in tx.write_set.drain() {
            self.memory.write_committed(loc, data, commit_version, tx.id);
        }

        tx.status = TxStatus::Committed;
        self.stats.committed += 1;
        TxResult::Committed
    }

    /// Abort a transaction explicitly.
    pub fn abort(&mut self, mut tx: Transaction) -> TxResult {
        tx.status = TxStatus::Aborted;
        self.stats.aborted += 1;
        TxResult::Aborted { reason: AbortReason::Explicit }
    }

    /// Get current statistics.
    pub fn get_stats(&self) -> StmStats {
        self.stats.clone()
    }

    /// Allocate memory within a transaction.
    pub fn allocate(&mut self, size: usize) -> MemoryLocation {
        self.memory.allocate(size)
    }

    /// Deallocate memory.
    pub fn deallocate(&mut self, loc: MemoryLocation) {
        self.memory.deallocate(loc);
    }

    /// Get the current global version.
    pub fn current_version(&self) -> u64 {
        self.version_clock.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stm_basic_transaction() {
        let mut runtime = StmRuntime::new(StmConfig::default());

        // Begin and commit a simple transaction
        let tx = runtime.begin_transaction();
        let result = runtime.commit(tx);
        assert_eq!(result, TxResult::Committed);

        let stats = runtime.get_stats();
        assert_eq!(stats.committed, 1);
        assert_eq!(stats.aborted, 0);
    }

    #[test]
    fn test_stm_abort_transaction() {
        let mut runtime = StmRuntime::new(StmConfig::default());

        let tx = runtime.begin_transaction();
        let result = runtime.abort(tx);
        assert_eq!(result, TxResult::Aborted { reason: AbortReason::Explicit });

        let stats = runtime.get_stats();
        assert_eq!(stats.committed, 0);
        assert_eq!(stats.aborted, 1);
    }

    #[test]
    fn test_stm_multiple_transactions() {
        let mut runtime = StmRuntime::new(StmConfig::default());

        for _ in 0..5 {
            let tx = runtime.begin_transaction();
            runtime.commit(tx);
        }

        let stats = runtime.get_stats();
        assert_eq!(stats.committed, 5);
    }
}