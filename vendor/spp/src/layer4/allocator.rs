//! Allocator-aware rollback: a thread-local bump allocator with
//! checkpoint/reset. Heap state is not in registers, so speculative regions
//! checkpoint the allocator and reset it on rollback — allocations made
//! after the checkpoint are dropped by truncation.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Mutex;

use super::SpeculationError;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AllocatorCheckpoint {
    pub allocation_count: usize,
    pub allocated_bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Allocation {
    /// Offset of this allocation within the pool. Offsets start at
    /// `POOL_BASE` (8), so `0` is never a valid allocation — it plays the
    /// role of null.
    pub ptr: usize,
    pub size: usize,
    pub checkpoint_id: usize,
}

/// First valid offset. Zero is reserved so "no allocation" is distinguishable.
const POOL_BASE: usize = 8;
/// Alignment of every allocation.
const ALIGN: usize = 8;

struct Pool {
    bytes: Vec<u8>,
}

impl Pool {
    fn bump(&mut self, size: usize) -> usize {
        let offset = POOL_BASE + self.bytes.len();
        let aligned = (offset + ALIGN - 1) & !(ALIGN - 1);
        let pad = aligned - offset;
        self.bytes.extend(std::iter::repeat(0u8).take(pad));
        self.bytes.extend(std::iter::repeat(0u8).take(size));
        aligned
    }

    fn truncate_to(&mut self, len: usize) {
        self.bytes.truncate(len);
    }

    fn len(&self) -> usize {
        self.bytes.len()
    }
}

pub struct SpeculativeAllocator {
    pool: Mutex<Pool>,
    checkpoints: Mutex<Vec<AllocatorCheckpoint>>,
    current_allocs: Mutex<HashMap<usize, Allocation>>,
}

impl Default for SpeculativeAllocator {
    fn default() -> Self {
        Self::new()
    }
}

impl SpeculativeAllocator {
    pub fn new() -> Self {
        Self {
            pool: Mutex::new(Pool { bytes: Vec::new() }),
            checkpoints: Mutex::new(Vec::new()),
            current_allocs: Mutex::new(HashMap::new()),
        }
    }

    /// Push a checkpoint: the pool length and allocation count at this
    /// moment. Returns the checkpoint id (its index).
    pub fn checkpoint(&self) -> usize {
        let mut checkpoints = self.checkpoints.lock().unwrap();
        let allocs = self.current_allocs.lock().unwrap();
        let pool_len = self.pool.lock().unwrap().len();
        checkpoints.push(AllocatorCheckpoint {
            allocation_count: allocs.len(),
            allocated_bytes: pool_len,
        });
        checkpoints.len() - 1
    }

    /// Allocate `size` bytes. Returns the pool offset (never 0; see
    /// [`Allocation::ptr`]). The allocation is charged to checkpoint
    /// `checkpoint_id` — resetting that checkpoint (or any later one)
    /// drops it.
    pub fn allocate(&self, size: usize, checkpoint_id: usize) -> usize {
        let mut pool = self.pool.lock().unwrap();
        let ptr = pool.bump(size);
        let mut allocs = self.current_allocs.lock().unwrap();
        allocs.insert(ptr, Allocation { ptr, size, checkpoint_id });
        ptr
    }

    /// Reset the most recent checkpoint: the pool truncates back to the
    /// checkpointed length, dropping every allocation made after it.
    /// Checkpoints pop in LIFO order (nested speculation).
    pub fn reset_checkpoint(&self) -> Result<(), SpeculationError> {
        let checkpoint = {
            let mut checkpoints = self.checkpoints.lock().unwrap();
            checkpoints.pop()
        };
        if let Some(cp) = checkpoint {
            self.pool.lock().unwrap().truncate_to(cp.allocated_bytes);
            let mut allocs = self.current_allocs.lock().unwrap();
            // Keep only allocations that live below the truncation point.
            // The checkpointed byte count is the pool length BEFORE the
            // allocations this checkpoint will reset, so allocations at
            // offsets >= POOL_BASE + allocated_bytes are dropped.
            allocs.retain(|_, a| a.ptr < POOL_BASE + cp.allocated_bytes);
            Ok(())
        } else {
            Err(SpeculationError { message: "no checkpoint to reset".into() })
        }
    }

    /// The number of live allocations (test/inspection aid).
    pub fn live_allocations(&self) -> usize {
        self.current_allocs.lock().unwrap().len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocations_get_distinct_nonzero_offsets() {
        let allocator = SpeculativeAllocator::new();
        let cp = allocator.checkpoint();
        let a = allocator.allocate(16, cp);
        let b = allocator.allocate(16, cp);
        let c = allocator.allocate(1, cp);
        assert_ne!(a, 0);
        assert_ne!(b, 0);
        assert_ne!(c, 0);
        assert_ne!(a, b);
        assert!(b >= a + 16); // no overlap
        assert_eq!(allocator.live_allocations(), 3);
    }

    #[test]
    fn allocations_are_aligned() {
        let allocator = SpeculativeAllocator::new();
        let cp = allocator.checkpoint();
        let a = allocator.allocate(3, cp); // unaligned size
        assert_eq!(a % ALIGN, 0);
        let b = allocator.allocate(3, cp);
        assert_eq!(b % ALIGN, 0);
        assert!(b >= a + 8); // 3 bytes padded to a full slot
    }

    #[test]
    fn reset_drops_allocations_made_after_checkpoint() {
        let allocator = SpeculativeAllocator::new();
        let cp0 = allocator.checkpoint();
        let a = allocator.allocate(16, cp0);
        assert_eq!(allocator.live_allocations(), 1);

        let cp1 = allocator.checkpoint();
        let b = allocator.allocate(16, cp1);
        let c = allocator.allocate(16, cp1);
        assert_eq!(allocator.live_allocations(), 3);

        allocator.reset_checkpoint().unwrap(); // drops b and c
        assert_eq!(allocator.live_allocations(), 1);

        // The next allocation reuses the truncated region.
        let d = allocator.allocate(16, cp0);
        assert_eq!(d, b);
        assert_eq!(allocator.live_allocations(), 2);
    }

    #[test]
    fn nested_checkpoints_pop_in_lifo_order() {
        let allocator = SpeculativeAllocator::new();
        let outer = allocator.checkpoint();
        let a = allocator.allocate(8, outer);

        let inner = allocator.checkpoint();
        let _b = allocator.allocate(8, inner);
        allocator.reset_checkpoint().unwrap(); // inner pops
        assert_eq!(allocator.live_allocations(), 1); // only `a` survives

        allocator.reset_checkpoint().unwrap(); // outer pops
        assert_eq!(allocator.live_allocations(), 0);
        let e = allocator.allocate(8, outer);
        assert_eq!(e, a); // pool fully rewound
    }

    #[test]
    fn reset_without_checkpoint_is_an_error() {
        let allocator = SpeculativeAllocator::new();
        assert!(allocator.reset_checkpoint().is_err());
    }
}
