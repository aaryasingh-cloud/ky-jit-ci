//! Three-layer rollback: registers → shadow pages → version counters.
//!
//! The shadow-page layer is real: regions are snapshotted byte-for-byte at
//! speculation start, writes go to the shadow copy, commit copies the shadow
//! back to the target, and rollback discards it (leaving the target
//! untouched). The register layer cannot capture real CPU registers in
//! portable safe Rust — [`RegisterState`] is a caller-provided state slot
//! that Tier 6 threads through its checkpoint stack; full register rollback
//! requires backend support. Memory rollback is complete.

use serde::{Deserialize, Serialize};
use std::sync::Mutex;

use super::SpeculationError;

/// Caller-provided register/state snapshot. Portable safe Rust cannot read
/// the machine's registers, so the caller records whatever execution state
/// it needs restored (spilled values, loop indices, etc.); the engine
/// stores and returns it through the checkpoint machinery.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RegisterState {
    pub gp_registers: [u64; 16],
    pub fp_registers: [u64; 32],
    pub flags: u64,
    pub rip: u64,
    pub rsp: u64,
}

/// A shadow page: a byte-for-byte snapshot of a memory region plus the
/// working copy written during speculation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ShadowPage {
    pub virtual_addr: usize,
    pub physical_addr: usize,
    pub size: usize,
    pub original_data: Vec<u8>,
    /// The working copy written during speculation. Commit copies this back
    /// to the target; rollback discards it.
    #[serde(default)]
    pub shadow_data: Vec<u8>,
}

/// The rollback engine: register slot + shadow-page set.
pub struct RollbackEngine {
    saved_registers: Mutex<Option<RegisterState>>,
    shadow_pages: Mutex<Vec<ShadowPage>>,
}

impl Default for RollbackEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl RollbackEngine {
    pub fn new() -> Self {
        Self {
            saved_registers: Mutex::new(None),
            shadow_pages: Mutex::new(Vec::new()),
        }
    }

    /// Store a caller-captured state snapshot in the engine's slot and
    /// return it. (There is no way to read the machine's registers from
    /// portable safe Rust; the caller supplies the state.)
    pub fn save_state(&self, state: RegisterState) -> RegisterState {
        *self.saved_registers.lock().unwrap() = Some(state.clone());
        state
    }

    /// Restore the previously stored state snapshot, if any.
    pub fn restore_registers(&self) -> Result<RegisterState, SpeculationError> {
        self.saved_registers
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| SpeculationError { message: "no saved register state".into() })
    }

    /// Snapshot the given `(address, size)` regions into shadow pages.
    ///
    /// # Safety contract (caller)
    /// Each region must be valid for reads of `size` bytes from
    /// `address` now, and valid for writes of the same extent at commit
    /// time; the regions must not be mutated through other aliases while
    /// the shadow is live. Single-threaded use.
    pub fn create_shadow_pages(&self, regions: &[(usize, usize)]) -> Vec<ShadowPage> {
        let mut pages = self.shadow_pages.lock().unwrap();
        let mut created = Vec::new();
        for &(addr, size) in regions {
            let mut original = vec![0u8; size];
            // SAFETY: the caller guarantees `addr..addr+size` is a valid
            // readable region for the lifetime of the shadow (see the
            // safety contract above).
            unsafe {
                std::ptr::copy_nonoverlapping(addr as *const u8, original.as_mut_ptr(), size);
            }
            let shadow_data = original.clone();
            created.push(ShadowPage {
                virtual_addr: addr,
                physical_addr: 0,
                size,
                original_data: original,
                shadow_data,
            });
        }
        pages.extend(created.iter().cloned());
        created
    }

    /// Write into a live shadow page's working copy. The target memory is
    /// not touched until commit.
    pub fn write_shadow(&self, page_index: usize, offset: usize, data: &[u8]) -> Result<(), SpeculationError> {
        let mut pages = self.shadow_pages.lock().unwrap();
        let page = pages
            .get_mut(page_index)
            .ok_or_else(|| SpeculationError { message: format!("no shadow page {}", page_index) })?;
        let end = offset
            .checked_add(data.len())
            .ok_or_else(|| SpeculationError { message: "offset overflow".into() })?;
        if end > page.size {
            return Err(SpeculationError { message: format!("write of {} bytes at {} exceeds page size {}", data.len(), offset, page.size) });
        }
        page.shadow_data[offset..end].copy_from_slice(data);
        Ok(())
    }

    /// Commit: copy every shadow page's working copy back to its target
    /// region, then drop the shadows.
    ///
    /// # Safety contract (caller)
    /// Same as [`create_shadow_pages`], for writes.
    pub fn commit_shadow_pages(&self) -> Result<(), SpeculationError> {
        let mut pages = self.shadow_pages.lock().unwrap();
        for page in pages.iter() {
            // SAFETY: the caller guaranteed the region is writable for
            // `page.size` bytes for the lifetime of the shadow.
            unsafe {
                std::ptr::copy_nonoverlapping(page.shadow_data.as_ptr(), page.virtual_addr as *mut u8, page.size);
            }
        }
        pages.clear();
        Ok(())
    }

    /// Rollback: discard every shadow page. The target regions keep their
    /// original bytes — that is the entire point.
    pub fn discard_shadow_pages(&self) -> Result<(), SpeculationError> {
        self.shadow_pages.lock().unwrap().clear();
        Ok(())
    }

    /// Number of live shadow pages (test/inspection aid).
    pub fn live_shadow_pages(&self) -> usize {
        self.shadow_pages.lock().unwrap().len()
    }
}

// Path-compatibility re-export: the previous inline module exposed the
// allocator, checkpoint and I/O types under `layer4::rollback::*` as well.
pub use super::allocator::{AllocatorCheckpoint, Allocation, SpeculativeAllocator};
pub use super::io_buffering::{IoBuffer, IoOperation, IoOpType};
pub use super::tier6::{Checkpoint, CheckpointStack};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadow_write_is_invisible_until_commit() {
        let engine = RollbackEngine::new();
        let mut buffer = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let regions = [(buffer.as_ptr() as usize, buffer.len())];
        let pages = engine.create_shadow_pages(&regions);
        assert_eq!(pages.len(), 1);
        assert_eq!(pages[0].original_data, buffer.to_vec());

        // Write into the shadow only.
        engine.write_shadow(0, 0, &[9, 9, 9]).unwrap();
        assert_eq!(buffer, [1, 2, 3, 4, 5, 6, 7, 8]); // target untouched

        // Commit copies the shadow back. The store goes through a raw
        // pointer the optimizer cannot track, so the buffer is observed
        // through a black_box to defeat stale register caching.
        engine.commit_shadow_pages().unwrap();
        let observed = std::hint::black_box(buffer);
        assert_eq!(observed, [9, 9, 9, 4, 5, 6, 7, 8]);
        assert_eq!(engine.live_shadow_pages(), 0);
    }

    #[test]
    fn rollback_leaves_target_untouched() {
        let engine = RollbackEngine::new();
        let mut buffer = [1u8, 2, 3, 4];
        let regions = [(buffer.as_ptr() as usize, buffer.len())];
        engine.create_shadow_pages(&regions);
        engine.write_shadow(0, 1, &[7, 7]).unwrap();
        engine.discard_shadow_pages().unwrap();
        assert_eq!(buffer, [1, 2, 3, 4]); // original bytes survive
        assert_eq!(engine.live_shadow_pages(), 0);
    }

    #[test]
    fn out_of_bounds_shadow_write_is_rejected() {
        let engine = RollbackEngine::new();
        let buffer = [0u8; 4];
        engine.create_shadow_pages(&[(buffer.as_ptr() as usize, 4)]);
        assert!(engine.write_shadow(0, 3, &[1, 2]).is_err()); // 3+2 > 4
        assert!(engine.write_shadow(0, 0, &[1, 2, 3, 4, 5]).is_err()); // 5 > 4
        assert!(engine.write_shadow(7, 0, &[1]).is_err()); // no such page
    }

    #[test]
    fn multiple_regions_shadow_independently() {
        let engine = RollbackEngine::new();
        let mut a = [1u8, 1];
        let mut b = [2u8, 2, 2];
        let regions = [
            (a.as_ptr() as usize, a.len()),
            (b.as_ptr() as usize, b.len()),
        ];
        let pages = engine.create_shadow_pages(&regions);
        assert_eq!(pages.len(), 2);
        engine.write_shadow(0, 0, &[8]).unwrap();
        engine.write_shadow(1, 0, &[9, 9]).unwrap();
        engine.commit_shadow_pages().unwrap();
        // Stores went through raw pointers, so observe via black_box.
        assert_eq!(std::hint::black_box(a), [8, 1]);
        assert_eq!(std::hint::black_box(b), [9, 9, 2]);
    }

    #[test]
    fn register_slot_round_trips_caller_state() {
        let engine = RollbackEngine::new();
        assert!(engine.restore_registers().is_err()); // nothing saved yet
        let state = RegisterState {
            gp_registers: [42; 16],
            flags: 0b1010,
            ..Default::default()
        };
        engine.save_state(state.clone());
        let restored = engine.restore_registers().unwrap();
        assert_eq!(restored.gp_registers[0], 42);
        assert_eq!(restored.flags, 0b1010);
    }
}
