// Transactional Memory — Software Transactional Memory memory management.
// Post-M5 (BASELINE Phase 11) optional research.

use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::Mutex;

use crate::tsx::transaction::TransactionId;

/// A memory location identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemoryLocation(pub u64);

/// A versioned value in transactional memory.
#[derive(Debug, Clone)]
pub struct VersionedValue {
    pub data: Vec<u8>,
    pub version: u64,
    pub writer: Option<TransactionId>,
}

/// Transactional memory with versioned values and per-location locks.
pub struct TransactionalMemory {
    pub memory: HashMap<MemoryLocation, VersionedValue>,
    pub locks: HashMap<MemoryLocation, Mutex<()>>,
    next_location: u64,
}

impl TransactionalMemory {
    /// Create a new transactional memory.
    pub fn new() -> Self {
        TransactionalMemory {
            memory: HashMap::new(),
            locks: HashMap::new(),
            next_location: 1,
        }
    }

    /// Read a memory location for a transaction.
    /// Returns the committed data if the location exists and is visible to the transaction.
    pub fn read(&self, tx: &crate::tsx::transaction::Transaction, loc: MemoryLocation) -> Option<Vec<u8>> {
        // First check transaction's write set
        if let Some(data) = tx.write_set.get(&loc) {
            return Some(data.clone());
        }

        // Then check committed memory
        if let Some(versioned) = self.memory.get(&loc) {
            // Visible if version <= transaction start version, or written by this transaction
            if versioned.version <= tx.start_version || versioned.writer == Some(tx.id) {
                return Some(versioned.data.clone());
            }
        }

        None
    }

    /// Write to a memory location within a transaction (staged in write set).
    pub fn write(&mut self, tx: &mut crate::tsx::transaction::Transaction, loc: MemoryLocation, data: Vec<u8>) {
        tx.write(loc, data);
    }

    /// Commit a write to memory (called at transaction commit).
    pub fn write_committed(&mut self, loc: MemoryLocation, data: Vec<u8>, version: u64, writer: TransactionId) {
        self.memory.insert(loc, VersionedValue {
            data,
            version,
            writer: Some(writer),
        });
    }

    /// Allocate a new memory location.
    pub fn allocate(&mut self, size: usize) -> MemoryLocation {
        let loc = MemoryLocation(self.next_location);
        self.next_location += 1;
        self.memory.insert(loc, VersionedValue {
            data: vec![0; size],
            version: 0,
            writer: None,
        });
        loc
    }

    /// Deallocate a memory location.
    pub fn deallocate(&mut self, loc: MemoryLocation) {
        self.memory.remove(&loc);
        self.locks.remove(&loc);
    }

    /// Get a lock for a memory location (for pessimistic concurrency control).
    pub fn get_lock(&mut self, loc: MemoryLocation) -> &Mutex<()> {
        self.locks.entry(loc).or_insert_with(|| Mutex::new(()))
    }

    /// Get the current version of a memory location.
    pub fn get_version(&self, loc: MemoryLocation) -> Option<u64> {
        self.memory.get(&loc).map(|v| v.version)
    }

    /// Get the data at a memory location (committed version only).
    pub fn get_data(&self, loc: MemoryLocation) -> Option<Vec<u8>> {
        self.memory.get(&loc).map(|v| v.data.clone())
    }
}

impl Default for TransactionalMemory {
    fn default() -> Self {
        Self::new()
    }
}

/// A transactional reference to a value of type T.
pub struct TxRef<T> {
    pub location: MemoryLocation,
    pub phantom: PhantomData<T>,
}

impl<T> TxRef<T> {
    /// Create a new TxRef from a memory location.
    pub fn new(location: MemoryLocation) -> Self {
        TxRef {
            location,
            phantom: PhantomData,
        }
    }

    /// Get the memory location.
    pub fn location(&self) -> MemoryLocation {
        self.location
    }
}

impl<T> Clone for TxRef<T> {
    fn clone(&self) -> Self {
        TxRef {
            location: self.location,
            phantom: PhantomData,
        }
    }
}

impl<T> Copy for TxRef<T> {}

/// A transactional box owning a value of type T.
pub struct TxBox<T> {
    pub location: MemoryLocation,
    pub phantom: PhantomData<T>,
}

impl<T> TxBox<T> {
    /// Create a new TxBox by allocating memory.
    pub fn new(memory: &mut TransactionalMemory, value: T) -> Self
    where
        T: AsRef<[u8]>,
    {
        let loc = memory.allocate(value.as_ref().len());
        if let Some(versioned) = memory.memory.get_mut(&loc) {
            versioned.data = value.as_ref().to_vec();
        }
        TxBox {
            location: loc,
            phantom: PhantomData,
        }
    }

    /// Create a new TxBox with a given size (uninitialized).
    pub fn new_uninit(memory: &mut TransactionalMemory, size: usize) -> Self {
        let loc = memory.allocate(size);
        TxBox {
            location: loc,
            phantom: PhantomData,
        }
    }

    /// Get the memory location.
    pub fn location(&self) -> MemoryLocation {
        self.location
    }

    /// Read the value within a transaction.
    pub fn read(&self, tx: &crate::tsx::transaction::Transaction, memory: &TransactionalMemory) -> Option<Vec<u8>> {
        memory.read(tx, self.location)
    }

    /// Write the value within a transaction.
    pub fn write(&self, tx: &mut crate::tsx::transaction::Transaction, memory: &mut TransactionalMemory, data: &[u8]) {
        memory.write(tx, self.location, data.to_vec());
    }
}

impl<T> Clone for TxBox<T> {
    fn clone(&self) -> Self {
        TxBox {
            location: self.location,
            phantom: PhantomData,
        }
    }
}

impl<T> Copy for TxBox<T> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_txref_deref() {
        let mut memory = TransactionalMemory::new();
        let loc = memory.allocate(8);
        memory.memory.get_mut(&loc).unwrap().data = vec![1, 2, 3, 4, 5, 6, 7, 8];

        let tx_ref = TxRef::<u64>::new(loc);
        assert_eq!(tx_ref.location(), loc);

        let tx = crate::tsx::transaction::Transaction::new(crate::tsx::transaction::TransactionId(1), 10);
        let data = memory.read(&tx, loc);
        assert_eq!(data, Some(vec![1, 2, 3, 4, 5, 6, 7, 8]));
    }

    #[test]
    fn test_txbox_allocation() {
        let mut memory = TransactionalMemory::new();
        let tx_box = TxBox::<Vec<u8>>::new(&mut memory, vec![10, 20, 30, 40]);

        let loc = tx_box.location();
        let versioned = memory.memory.get(&loc).unwrap();
        assert_eq!(versioned.data, vec![10, 20, 30, 40]);
        assert_eq!(versioned.version, 0);
    }

    #[test]
    fn test_txbox_uninit() {
        let mut memory = TransactionalMemory::new();
        let tx_box = TxBox::<Vec<u8>>::new_uninit(&mut memory, 16);

        let loc = tx_box.location();
        let versioned = memory.memory.get(&loc).unwrap();
        assert_eq!(versioned.data.len(), 16);
        assert!(versioned.data.iter().all(|&b| b == 0));
    }

    #[test]
    fn test_txbox_read_write() {
        let mut memory = TransactionalMemory::new();
        let tx_box = TxBox::<Vec<u8>>::new(&mut memory, vec![1, 2, 3]);

        let mut tx = crate::tsx::transaction::Transaction::new(crate::tsx::transaction::TransactionId(1), 10);

        // Read
        let data = tx_box.read(&tx, &memory);
        assert_eq!(data, Some(vec![1, 2, 3]));

        // Write
        tx_box.write(&mut tx, &mut memory, &[4, 5, 6]);
        let data = tx_box.read(&tx, &memory);
        assert_eq!(data, Some(vec![4, 5, 6]));
    }

    #[test]
    fn test_transactional_memory_basic() {
        let mut memory = TransactionalMemory::new();
        let loc = memory.allocate(4);

        // Write committed data
        memory.write_committed(loc, vec![1, 2, 3, 4], 5, TransactionId(100));

        let versioned = memory.memory.get(&loc).unwrap();
        assert_eq!(versioned.data, vec![1, 2, 3, 4]);
        assert_eq!(versioned.version, 5);
        assert_eq!(versioned.writer, Some(TransactionId(100)));
    }

    #[test]
    fn test_transactional_memory_deallocate() {
        let mut memory = TransactionalMemory::new();
        let loc = memory.allocate(8);
        assert!(memory.memory.contains_key(&loc));

        memory.deallocate(loc);
        assert!(!memory.memory.contains_key(&loc));
    }

    #[test]
    fn test_multiple_allocations() {
        let mut memory = TransactionalMemory::new();
        let loc1 = memory.allocate(4);
        let loc2 = memory.allocate(8);
        let loc3 = memory.allocate(16);

        assert_ne!(loc1.0, loc2.0);
        assert_ne!(loc2.0, loc3.0);
        assert_ne!(loc1.0, loc3.0);
    }
}