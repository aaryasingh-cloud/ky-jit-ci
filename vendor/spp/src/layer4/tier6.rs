//! Tier 6 — Optimized speculation (~150-550 cycles), the universal fallback.
//!
//! Composes the real primitives: shadow pages (memory rollback), version
//! counters (conflict detection), the speculative allocator (heap rollback)
//! and the I/O buffer (deferred side effects), all threaded through the
//! nested checkpoint stack.
//!
//! Semantics:
//! - **commit**: shadow pages are copied back to their targets; deferred
//!   I/O is flushed; the checkpoint pops.
//! - **rollback**: shadows are discarded (targets keep original bytes),
//!   version counters are restored from the snapshot, the allocator resets
//!   to the checkpoint (post-checkpoint allocations are dropped), and
//!   deferred I/O is DISCARDED — buffered side effects never happened.
//!
//! The register layer is a caller-provided state slot (see
//! [`crate::layer4::rollback`] docs): portable safe Rust cannot capture the
//! machine's registers, so memory rollback is complete and register
//! rollback requires backend support.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::allocator::SpeculativeAllocator;
use super::io_buffering::IoBuffer;
use super::rollback::{RegisterState, RollbackEngine, ShadowPage};
use super::SpeculationError;

/// A checkpoint: register slot + shadow pages + version-counter snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Checkpoint {
    pub reg: RegisterState,
    pub page: Vec<ShadowPage>,
    pub counters: HashMap<usize, u64>,
}

/// Explicit stack of checkpoints — nested speculation pops in LIFO order.
pub struct CheckpointStack {
    stack: Mutex<Vec<Checkpoint>>,
}

impl Default for CheckpointStack {
    fn default() -> Self {
        Self::new()
    }
}

impl CheckpointStack {
    pub fn new() -> Self {
        Self { stack: Mutex::new(Vec::new()) }
    }

    pub fn push(&self, cp: Checkpoint) {
        self.stack.lock().unwrap().push(cp);
    }

    pub fn pop(&self) -> Option<Checkpoint> {
        self.stack.lock().unwrap().pop()
    }

    pub fn current(&self) -> Option<Checkpoint> {
        self.stack.lock().unwrap().last().cloned()
    }

    pub fn depth(&self) -> usize {
        self.stack.lock().unwrap().len()
    }
}

/// Tier 6: optimized speculation with three-layer rollback.
pub struct Tier6 {
    rollback_engine: RollbackEngine,
    allocator: SpeculativeAllocator,
    checkpoint_stack: CheckpointStack,
    io_buffer: IoBuffer,
    version_counters: Arc<Mutex<HashMap<usize, AtomicU64>>>,
}

impl Default for Tier6 {
    fn default() -> Self {
        Self::new()
    }
}

impl Tier6 {
    pub fn new() -> Self {
        Self {
            rollback_engine: RollbackEngine::new(),
            allocator: SpeculativeAllocator::new(),
            checkpoint_stack: CheckpointStack::new(),
            io_buffer: IoBuffer::new(),
            version_counters: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Access the I/O buffer (to buffer writes inside a speculative region).
    pub fn io(&self) -> &IoBuffer {
        &self.io_buffer
    }

    /// Access the speculative allocator.
    pub fn allocator(&self) -> &SpeculativeAllocator {
        &self.allocator
    }

    /// Bump the version counter for an address (a write happened).
    pub fn bump_counter(&self, addr: usize) {
        let mut counters = self.version_counters.lock().unwrap();
        counters
            .entry(addr)
            .or_insert(AtomicU64::new(0))
            .fetch_add(1, Ordering::SeqCst);
    }

    /// Read the version counter for an address.
    pub fn counter_of(&self, addr: usize) -> u64 {
        let counters = self.version_counters.lock().unwrap();
        counters.get(&addr).map(|c| c.load(Ordering::SeqCst)).unwrap_or(0)
    }

    /// Execute a speculative region with three-layer rollback. No shadow
    /// pages are created (no regions supplied); see
    /// [`Tier6::execute_with_regions`] for memory-shadowed regions.
    pub fn execute<F, R>(&self, f: F) -> Result<R, SpeculationError>
    where
        F: FnOnce() -> Result<R, SpeculationError>,
    {
        self.execute_inner(&[], f)
    }

    /// Execute a speculative region whose memory writes go through shadow
    /// pages. `regions` is `(address, size)` pairs with the safety contract
    /// of [`RollbackEngine::create_shadow_pages`].
    ///
    /// # Safety contract (caller)
    /// Each region must be valid for reads of `size` bytes for the lifetime
    /// of the speculation and writable at commit; single-threaded use.
    pub fn execute_with_regions<F, R>(&self, regions: &[(usize, usize)], f: F) -> Result<R, SpeculationError>
    where
        F: FnOnce() -> Result<R, SpeculationError>,
    {
        self.execute_inner(regions, f)
    }

    fn execute_inner<F, R>(&self, regions: &[(usize, usize)], f: F) -> Result<R, SpeculationError>
    where
        F: FnOnce() -> Result<R, SpeculationError>,
    {
        // Layer 1: register slot (caller-provided state; see module docs).
        let reg_checkpoint = self.rollback_engine.restore_registers().unwrap_or_default();

        // Layer 2: shadow pages (~100-500 cycles).
        let page_checkpoint = self.rollback_engine.create_shadow_pages(regions);

        // Layer 3: version counters (~10-50 cycles/op).
        let counter_checkpoint = self.snapshot_counters();

        // Allocator checkpoint: heap state is not in registers.
        let _alloc_checkpoint = self.allocator.checkpoint();

        // Nested checkpoint. The counter snapshot is cloned into the
        // checkpoint; the original stays live for the rollback path.
        self.checkpoint_stack.push(Checkpoint {
            reg: reg_checkpoint,
            page: page_checkpoint,
            counters: counter_checkpoint.clone(),
        });

        // Execute the speculative region.
        let result = f();

        match result {
            Ok(value) => {
                // Commit: shadows land, I/O flushes.
                self.rollback_engine.commit_shadow_pages()?;
                self.io_buffer.flush_deferred().map_err(|e| SpeculationError { message: format!("I/O flush failed: {}", e) })?;
                self.checkpoint_stack.pop();
                Ok(value)
            }
            Err(e) => {
                // Rollback: shadows discarded, counters restored, allocator
                // rewound, deferred I/O discarded (never happened).
                self.rollback_engine.discard_shadow_pages()?;
                self.restore_counters(&counter_checkpoint);
                self.allocator.reset_checkpoint()?;
                self.io_buffer.discard_deferred();
                self.checkpoint_stack.pop();
                Err(e)
            }
        }
    }

    fn snapshot_counters(&self) -> HashMap<usize, u64> {
        let counters = self.version_counters.lock().unwrap();
        counters
            .iter()
            .map(|(k, v)| (*k, v.load(Ordering::SeqCst)))
            .collect()
    }

    fn restore_counters(&self, snapshot: &HashMap<usize, u64>) {
        let mut counters = self.version_counters.lock().unwrap();
        // Exact-state restore: entries in the snapshot get their value
        // back; entries created after the snapshot are removed — otherwise
        // a counter first bumped INSIDE the failed region would survive the
        // rollback.
        counters.retain(|addr, _| snapshot.contains_key(addr));
        for (addr, value) in snapshot {
            if let Some(counter) = counters.get(addr) {
                counter.store(*value, Ordering::SeqCst);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_region_rolls_memory_back_completely() {
        let tier6 = Tier6::new();
        let mut buffer = [1u8, 2, 3, 4];
        let regions = [(buffer.as_ptr() as usize, buffer.len())];

        // Bump a counter and write via the shadow inside the region, then fail.
        let result: Result<(), SpeculationError> = tier6.execute_with_regions(&regions, || {
            tier6.bump_counter(0x1000);
            // Write through the shadow: page 0 was just created for the region.
            tier6.rollback_engine.write_shadow(0, 0, &[9, 9, 9])?;
            Err(SpeculationError { message: "conflict".into() })
        });
        assert!(result.is_err());

        // Memory restored, counter restored.
        assert_eq!(buffer, [1, 2, 3, 4]);
        assert_eq!(tier6.counter_of(0x1000), 0);
        assert_eq!(tier6.checkpoint_stack.depth(), 0);
    }

    #[test]
    fn successful_region_commits_memory_and_counters() {
        let tier6 = Tier6::new();
        let mut buffer = [1u8, 2, 3, 4];
        let regions = [(buffer.as_ptr() as usize, buffer.len())];

        let result: Result<(), SpeculationError> = tier6.execute_with_regions(&regions, || {
            tier6.bump_counter(0x2000);
            tier6.rollback_engine.write_shadow(0, 1, &[8, 8])?;
            Ok(())
        });
        assert!(result.is_ok());

        // Shadow committed: target updated; counter persists. The store
        // went through a raw pointer, so observe via black_box.
        assert_eq!(std::hint::black_box(buffer), [1, 8, 8, 4]);
        assert_eq!(tier6.counter_of(0x2000), 1);
    }

    #[test]
    fn deferred_io_flushes_on_commit_and_vanishes_on_rollback() {
        let mut fds = [0i32; 2];
        // SAFETY: plain libc pipe into a valid local array.
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        let (read_end, write_end) = (fds[0], fds[1]);

        let tier6 = Tier6::new();
        // Commit path: the buffered write reaches the pipe.
        let ok: Result<(), SpeculationError> = tier6.execute(|| {
            tier6.io().buffer_write(write_end, b"commit".to_vec());
            Ok(())
        });
        assert!(ok.is_ok());
        let mut got = vec![0u8; 16];
        // SAFETY: read into a valid local buffer.
        let n = unsafe { libc::read(read_end, got.as_mut_ptr() as *mut libc::c_void, 16) };
        assert_eq!(&got[..n as usize], b"commit");

        // Rollback path: the buffered write is discarded.
        let bad: Result<(), SpeculationError> = tier6.execute(|| {
            tier6.io().buffer_write(write_end, b"rollback".to_vec());
            Err(SpeculationError { message: "abort".into() })
        });
        assert!(bad.is_err());
        // Non-blocking probe: pipe must be empty. O_NONBLOCK goes on the
        // READ end — a blocking read on an empty pipe would hang forever.
        // SAFETY: fcntl/read on fds we own.
        unsafe { libc::fcntl(read_end, libc::F_SETFL, libc::O_NONBLOCK) };
        let n = unsafe { libc::read(read_end, got.as_mut_ptr() as *mut libc::c_void, 16) };
        assert!(n < 0, "pipe must be empty after rollback");

        // SAFETY: closing fds we own.
        unsafe {
            libc::close(read_end);
            libc::close(write_end);
        }
    }

    #[test]
    fn allocator_rolls_back_on_failure() {
        let tier6 = Tier6::new();
        let before: Result<(), SpeculationError> = tier6.execute(|| {
            let cp = tier6.allocator().checkpoint();
            let _leak = tier6.allocator().allocate(64, cp);
            Ok(())
        });
        assert!(before.is_ok());
        assert_eq!(tier6.allocator().live_allocations(), 1);

        let failed: Result<(), SpeculationError> = tier6.execute(|| {
            let cp = tier6.allocator().checkpoint();
            let _dropped = tier6.allocator().allocate(64, cp);
            Err(SpeculationError { message: "abort".into() })
        });
        assert!(failed.is_err());
        // The failed region's allocation is gone; the committed one remains.
        assert_eq!(tier6.allocator().live_allocations(), 1);
    }

    #[test]
    fn nested_regions_pop_in_lifo_order() {
        let tier6 = Tier6::new();
        let outer: Result<(), SpeculationError> = tier6.execute(|| {
            assert_eq!(tier6.checkpoint_stack.depth(), 1);
            let inner: Result<(), SpeculationError> = tier6.execute(|| {
                assert_eq!(tier6.checkpoint_stack.depth(), 2);
                Ok(())
            });
            assert!(inner.is_ok());
            assert_eq!(tier6.checkpoint_stack.depth(), 1);
            Ok(())
        });
        assert!(outer.is_ok());
        assert_eq!(tier6.checkpoint_stack.depth(), 0);
    }

    #[test]
    fn checkpoint_stack_lifo() {
        let stack = CheckpointStack::new();
        let cp = Checkpoint {
            reg: RegisterState::default(),
            page: vec![],
            counters: HashMap::new(),
        };
        stack.push(cp.clone());
        assert!(stack.current().is_some());
        assert_eq!(stack.depth(), 1);
        let popped = stack.pop();
        assert!(popped.is_some());
        assert_eq!(stack.depth(), 0);
        assert!(stack.pop().is_none());
    }
}
