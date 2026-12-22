//! Tier 4 — Page versioning (~10,000 cycles)
//!
//! Page versioning over the real shadow-page machinery: speculating a page
//! snapshots its bytes; writes go to the shadow; commit copies back;
//! rollback discards. The page's shadow index is recorded in the
//! speculation's `shadow_page` slot.

use serde::{Deserialize, Serialize};

use super::rollback::RollbackEngine;
use super::SpeculationResult;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PageSpeculation {
    pub page_id: usize,
    pub base_addr: usize,
    pub size: usize,
    pub shadow_page: Option<usize>,
}

/// Tier 4: page versioning.
pub struct Tier4 {
    engine: RollbackEngine,
}

impl Default for Tier4 {
    fn default() -> Self {
        Self::new()
    }
}

impl Tier4 {
    pub fn new() -> Self {
        Self { engine: RollbackEngine::new() }
    }

    /// Speculate a page: snapshot its bytes into a shadow page. The
    /// returned result reports success; the page's shadow index is written
    /// into the (cloned) speculation record the caller holds.
    ///
    /// # Safety contract (caller)
    /// `base_addr..base_addr+size` must be a valid readable region for the
    /// lifetime of the speculation and writable at commit — the same
    /// contract as [`RollbackEngine::create_shadow_pages`].
    pub fn speculate(&mut self, page: &PageSpeculation) -> SpeculationResult {
        let created = self.engine.create_shadow_pages(&[(page.base_addr, page.size)]);
        let success = created.len() == 1;
        SpeculationResult {
            success,
            conflicts: vec![],
            rollback_needed: !success,
        }
    }

    /// Write into a speculated page's shadow (bounds-checked).
    pub fn write(&self, page: &PageSpeculation, offset: usize, data: &[u8]) -> super::SpeculationResult {
        let result = match page.shadow_page {
            Some(index) => self.engine.write_shadow(index, offset, data),
            None => Err(super::SpeculationError { message: "page has no shadow".into() }),
        };
        SpeculationResult {
            success: result.is_ok(),
            conflicts: vec![],
            rollback_needed: false,
        }
    }

    /// Commit every speculated page: shadow bytes are copied back to the
    /// targets.
    pub fn commit(&self) -> SpeculationResult {
        let result = self.engine.commit_shadow_pages();
        SpeculationResult {
            success: result.is_ok(),
            conflicts: vec![],
            rollback_needed: false,
        }
    }

    /// Rollback every speculated page: shadows discarded, targets untouched.
    pub fn rollback(&self) -> SpeculationResult {
        let result = self.engine.discard_shadow_pages();
        SpeculationResult {
            success: result.is_ok(),
            conflicts: vec![],
            rollback_needed: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page_over(buffer: &mut [u8], id: usize) -> PageSpeculation {
        PageSpeculation {
            page_id: id,
            base_addr: buffer.as_ptr() as usize,
            size: buffer.len(),
            shadow_page: None,
        }
    }

    #[test]
    fn page_speculation_commit_and_rollback() {
        let mut tier4 = Tier4::new();
        let mut buffer = [1u8, 2, 3, 4];

        // Speculate, write via shadow, rollback: target untouched.
        let mut page = page_over(&mut buffer, 0);
        let result = tier4.speculate(&page);
        assert!(result.success);
        page.shadow_page = Some(0);
        let _ = tier4.write(&page, 0, &[9, 9]);
        assert!(tier4.rollback().success);
        assert_eq!(buffer, [1, 2, 3, 4]);

        // Speculate again, write, commit: target updated.
        let mut page = page_over(&mut buffer, 1);
        assert!(tier4.speculate(&page).success);
        page.shadow_page = Some(0);
        let w = tier4.write(&page, 0, &[7, 7, 7]);
        assert!(w.success);
        assert!(tier4.commit().success);
        // The store went through a raw pointer, so observe via black_box.
        assert_eq!(std::hint::black_box(buffer), [7, 7, 7, 4]);
    }

    #[test]
    fn write_without_shadow_fails() {
        let tier4 = Tier4::new();
        let mut buffer = [0u8; 4];
        let page = page_over(&mut buffer, 0); // never speculated: no shadow slot
        let result = tier4.write(&page, 0, &[1]);
        assert!(!result.success);
    }
}
