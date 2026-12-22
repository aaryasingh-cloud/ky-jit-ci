// Transaction Management — Software Transactional Memory transaction handling.
// Post-M5 (BASELINE Phase 11) optional research.

use std::collections::{HashMap, HashSet};

use crate::tsx::memory::MemoryLocation;
use crate::tsx::stm::StmRuntime;

/// Unique identifier for a transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TransactionId(pub u64);

/// Transaction status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TxStatus {
    Active,
    Committing,
    Committed,
    Aborted,
}

/// Result of a transaction operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TxResult {
    Committed,
    Aborted { reason: AbortReason },
    Conflict,
}

/// Reason for transaction abort.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbortReason {
    ValidationFailed,
    Conflict,
    Explicit,
    ResourceExhausted,
}

/// A software transaction with read/write sets.
pub struct Transaction {
    pub id: TransactionId,
    pub read_set: HashSet<MemoryLocation>,
    pub write_set: HashMap<MemoryLocation, Vec<u8>>,
    pub start_version: u64,
    pub status: TxStatus,
}

impl Transaction {
    /// Create a new transaction.
    pub fn new(id: TransactionId, start_version: u64) -> Self {
        Transaction {
            id,
            read_set: HashSet::new(),
            write_set: HashMap::new(),
            start_version,
            status: TxStatus::Active,
        }
    }

    /// Read a memory location within the transaction.
    /// Returns the data if in write-set, otherwise None (to be read from memory).
    pub fn read(&mut self, location: MemoryLocation) -> Option<Vec<u8>> {
        self.read_set.insert(location);
        self.write_set.get(&location).cloned()
    }

    /// Write to a memory location within the transaction.
    pub fn write(&mut self, location: MemoryLocation, data: Vec<u8>) {
        self.write_set.insert(location, data);
        self.read_set.insert(location); // Writes imply reads for conflict detection
    }

    /// Validate the transaction against the current runtime state.
    pub fn validate(&self, runtime: &StmRuntime) -> Result<(), AbortReason> {
        let current_version = runtime.current_version();

        // Check if any read location has been modified since transaction start
        for loc in &self.read_set {
            if let Some(versioned) = runtime.memory.memory.get(loc) {
                if versioned.version > self.start_version {
                    // Check if the writer is not this transaction
                    if versioned.writer != Some(self.id) {
                        return Err(AbortReason::ValidationFailed);
                    }
                }
            }
        }

        // Check write-write conflicts with other active transactions
        for (loc, _) in &self.write_set {
            if let Some(versioned) = runtime.memory.memory.get(loc) {
                if versioned.version > self.start_version {
                    if versioned.writer != Some(self.id) {
                        return Err(AbortReason::Conflict);
                    }
                }
            }
        }

        Ok(())
    }

    /// Get the number of read locations.
    pub fn read_count(&self) -> usize {
        self.read_set.len()
    }

    /// Get the number of write locations.
    pub fn write_count(&self) -> usize {
        self.write_set.len()
    }

    /// Check if the transaction is active.
    pub fn is_active(&self) -> bool {
        self.status == TxStatus::Active
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_transaction_creation() {
        let id = TransactionId(42);
        let tx = Transaction::new(id, 100);
        assert_eq!(tx.id, id);
        assert_eq!(tx.start_version, 100);
        assert_eq!(tx.status, TxStatus::Active);
        assert_eq!(tx.read_count(), 0);
        assert_eq!(tx.write_count(), 0);
    }

    #[test]
    fn test_transaction_read_write() {
        let id = TransactionId(1);
        let mut tx = Transaction::new(id, 10);
        let loc = MemoryLocation(100);

        // Write then read
        tx.write(loc, vec![1, 2, 3, 4]);
        assert_eq!(tx.write_count(), 1);
        assert_eq!(tx.read_count(), 1); // Write implies read

        let data = tx.read(loc);
        assert_eq!(data, Some(vec![1, 2, 3, 4]));
    }

    #[test]
    fn test_transaction_read_not_in_writeset() {
        let id = TransactionId(2);
        let mut tx = Transaction::new(id, 10);
        let loc = MemoryLocation(200);

        // Read without prior write
        let data = tx.read(loc);
        assert_eq!(data, None);
        assert_eq!(tx.read_count(), 1);
        assert_eq!(tx.write_count(), 0);
    }

    #[test]
    fn test_transaction_multiple_locations() {
        let id = TransactionId(3);
        let mut tx = Transaction::new(id, 10);

        tx.write(MemoryLocation(1), vec![1]);
        tx.write(MemoryLocation(2), vec![2, 2]);
        tx.write(MemoryLocation(3), vec![3, 3, 3]);
        tx.read(MemoryLocation(4));

        assert_eq!(tx.write_count(), 3);
        assert_eq!(tx.read_count(), 4); // 3 writes + 1 read
    }

    #[test]
    fn test_tx_result_variants() {
        assert_eq!(TxResult::Committed, TxResult::Committed);
        assert_eq!(
            TxResult::Aborted { reason: AbortReason::ValidationFailed },
            TxResult::Aborted { reason: AbortReason::ValidationFailed }
        );
        assert_eq!(TxResult::Conflict, TxResult::Conflict);
    }
}