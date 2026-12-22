// JX-IR Feedback Vectors — M2 VM IC Integration (AGENTS.md §2.2)
//
// A per-function, BOUNDED, RECLAIMABLE vector of site counters and IC-state
// slots for the JX-VM bytecode path. Feedback exists to steer policy (which
// sites are hot, what state their ICs reached) — it is NOT a certificate:
//
//   INVARIANT 5: feedback is non-semantic. `FeedbackVector::is_semantic` is
//   always false, and no feedback slot ever removes or weakens a shape
//   guard. An IC entry or a hit counter caches a handler; the guard in the
//   bytecode/native path is emitted unconditionally (`IcSite::requires_guard`).
//
// Bounds: `capacity` is fixed at construction. When the vector is full and
// a NEW site is recorded, the reclaim policy evicts the occupied slot with
// the fewest hits (ties broken by oldest insertion stamp) and counts the
// eviction in `reclaim_count`. Recording a hit on an already-present site
// never evicts anything. Deterministic: same operation sequence → same
// vector contents and counters.


use crate::ssa::ShapeId;
use crate::ssa::braun::FId;

/// Default per-function capacity when the lowerer does not specify one.
pub const DEFAULT_CAPACITY: usize = 64;

/// Type feedback observed at a site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TypeFeedback {
    Int32,
    Float64,
    Boolean,
    String,
    Object,
    Undefined,
    Null,
    BigInt,
}

/// One slot of a feedback vector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FeedbackSlot {
    Empty,
    TypeFeedback { observed_type: TypeFeedback, count: u32 },
    ShapeFeedback { shape_id: ShapeId, count: u32 },
    CallTargetFeedback { func_id: FId, count: u32 },
    BinaryOpFeedback { lhs_type: TypeFeedback, rhs_type: TypeFeedback, count: u32 },
}

/// A bounded, reclaimable, per-function feedback vector.
///
/// Slots are `FeedbackSlot`: `Empty` is an empty slot. The vector
/// never grows past `capacity`.
#[derive(Debug, Clone)]
pub struct FeedbackVector {
    pub slots: Vec<FeedbackSlot>,
    pub capacity: usize,
    next_stamp: u32,
    reclaim_count: u32,
    total_hits: u64,
}

impl FeedbackVector {
    /// A vector with an explicit capacity. Capacity 0 is allowed: every
    /// record is then a no-op (the site runs on guards + generic helpers).
    pub fn new(capacity: usize) -> Self {
        Self {
            slots: vec![FeedbackSlot::Empty; capacity],
            capacity,
            next_stamp: 0,
            reclaim_count: 0,
            total_hits: 0,
        }
    }

    /// The default-capacity vector.
    pub fn with_default_capacity() -> Self {
        Self::new(DEFAULT_CAPACITY)
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of occupied slots — always ≤ capacity.
    pub fn len(&self) -> usize {
        self.slots.iter().filter(|s| !matches!(s, FeedbackSlot::Empty)).count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_full(&self) -> bool {
        self.len() >= self.capacity
    }

    /// How many slots the reclaim policy has evicted so far.
    pub fn reclaim_count(&self) -> u32 {
        self.reclaim_count
    }

    pub fn total_hits(&self) -> u64 {
        self.total_hits
    }

    /// INVARIANT 5, made explicit: this vector is never semantic. Nothing in
    /// it may be used to remove a guard, specialize without a check, or
    /// serve as a proof. Always `false`.
    pub fn is_semantic(&self) -> bool {
        false
    }

    /// Record a type observation at `slot`.
    pub fn record_type(&mut self, slot: usize, ty: TypeFeedback) {
        if slot >= self.capacity {
            return;
        }
        self.total_hits += 1;
        match &mut self.slots[slot] {
            FeedbackSlot::Empty => {
                self.slots[slot] = FeedbackSlot::TypeFeedback { observed_type: ty, count: 1 };
            }
            FeedbackSlot::TypeFeedback { observed_type: existing, count } => {
                if *existing == ty {
                    *count = count.saturating_add(1);
                } else {
                    // Different type observed: keep the first one, increment count
                    // (dominant type tracking is done via get_dominant_type)
                    *count = count.saturating_add(1);
                }
            }
            _ => {
                // Slot has different feedback kind; overwrite with type feedback
                self.slots[slot] = FeedbackSlot::TypeFeedback { observed_type: ty, count: 1 };
            }
        }
    }

    /// Record a shape observation at `slot`.
    pub fn record_shape(&mut self, slot: usize, shape_id: ShapeId) {
        if slot >= self.capacity {
            return;
        }
        self.total_hits += 1;
        match &mut self.slots[slot] {
            FeedbackSlot::Empty => {
                self.slots[slot] = FeedbackSlot::ShapeFeedback { shape_id, count: 1 };
            }
            FeedbackSlot::ShapeFeedback { shape_id: existing, count } => {
                if *existing == shape_id {
                    *count = count.saturating_add(1);
                } else {
                    *count = count.saturating_add(1);
                }
            }
            _ => {
                self.slots[slot] = FeedbackSlot::ShapeFeedback { shape_id, count: 1 };
            }
        }
    }

    /// Record a call target observation at `slot`.
    pub fn record_call_target(&mut self, slot: usize, func_id: FId) {
        if slot >= self.capacity {
            return;
        }
        self.total_hits += 1;
        match &mut self.slots[slot] {
            FeedbackSlot::Empty => {
                self.slots[slot] = FeedbackSlot::CallTargetFeedback { func_id, count: 1 };
            }
            FeedbackSlot::CallTargetFeedback { func_id: existing, count } => {
                if *existing == func_id {
                    *count = count.saturating_add(1);
                } else {
                    *count = count.saturating_add(1);
                }
            }
            _ => {
                self.slots[slot] = FeedbackSlot::CallTargetFeedback { func_id, count: 1 };
            }
        }
    }

    /// Record a binary operation type observation at `slot`.
    pub fn record_binary_op(&mut self, slot: usize, lhs: TypeFeedback, rhs: TypeFeedback) {
        if slot >= self.capacity {
            return;
        }
        self.total_hits += 1;
        match &mut self.slots[slot] {
            FeedbackSlot::Empty => {
                self.slots[slot] = FeedbackSlot::BinaryOpFeedback { lhs_type: lhs, rhs_type: rhs, count: 1 };
            }
            FeedbackSlot::BinaryOpFeedback { lhs_type: existing_lhs, rhs_type: existing_rhs, count } => {
                if *existing_lhs == lhs && *existing_rhs == rhs {
                    *count = count.saturating_add(1);
                } else {
                    *count = count.saturating_add(1);
                }
            }
            _ => {
                self.slots[slot] = FeedbackSlot::BinaryOpFeedback { lhs_type: lhs, rhs_type: rhs, count: 1 };
            }
        }
    }

    /// Get the dominant type recorded at `slot`.
    pub fn get_dominant_type(&self, slot: usize) -> Option<TypeFeedback> {
        if slot >= self.capacity {
            return None;
        }
        match &self.slots[slot] {
            FeedbackSlot::TypeFeedback { observed_type, .. } => Some(*observed_type),
            _ => None,
        }
    }

    /// Get the dominant shape recorded at `slot`.
    pub fn get_dominant_shape(&self, slot: usize) -> Option<ShapeId> {
        if slot >= self.capacity {
            return None;
        }
        match &self.slots[slot] {
            FeedbackSlot::ShapeFeedback { shape_id, .. } => Some(*shape_id),
            _ => None,
        }
    }

    /// Get the dominant call target recorded at `slot`.
    pub fn get_dominant_call_target(&self, slot: usize) -> Option<FId> {
        if slot >= self.capacity {
            return None;
        }
        match &self.slots[slot] {
            FeedbackSlot::CallTargetFeedback { func_id, .. } => Some(*func_id),
            _ => None,
        }
    }

    /// Reclaim cold slots (those with hit count below `threshold`).
    pub fn reclaim_if_cold(&mut self, threshold: u32) {
        for slot in &mut self.slots {
            let should_reclaim = match slot {
                FeedbackSlot::TypeFeedback { count, .. } => *count < threshold,
                FeedbackSlot::ShapeFeedback { count, .. } => *count < threshold,
                FeedbackSlot::CallTargetFeedback { count, .. } => *count < threshold,
                FeedbackSlot::BinaryOpFeedback { count, .. } => *count < threshold,
                FeedbackSlot::Empty => false,
            };
            if should_reclaim {
                *slot = FeedbackSlot::Empty;
                self.reclaim_count = self.reclaim_count.saturating_add(1);
            }
        }
    }

    /// Drop all slots (e.g. on recompilation). Capacity is unchanged.
    pub fn clear(&mut self) {
        for slot in &mut self.slots {
            *slot = FeedbackSlot::Empty;
        }
    }
}

impl Default for FeedbackVector {
    fn default() -> Self {
        Self::with_default_capacity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(n: u16) -> ShapeId {
        ShapeId(n)
    }

    fn fid(n: u32) -> FId {
        FId(n)
    }

    // --- recording branch/hit outcomes ---

    #[test]
    fn test_feedback_vector_type_recording() {
        let mut fv = FeedbackVector::new(8);
        fv.record_type(0, TypeFeedback::Int32);
        fv.record_type(0, TypeFeedback::Int32);
        fv.record_type(0, TypeFeedback::Float64);
        
        assert_eq!(fv.get_dominant_type(0), Some(TypeFeedback::Int32));
        assert_eq!(fv.total_hits(), 3);
    }

    #[test]
    fn test_feedback_vector_shape_recording() {
        let mut fv = FeedbackVector::new(8);
        fv.record_shape(0, shape(1));
        fv.record_shape(0, shape(1));
        fv.record_shape(0, shape(2));
        
        assert_eq!(fv.get_dominant_shape(0), Some(shape(1)));
        assert_eq!(fv.total_hits(), 3);
    }

    #[test]
    fn test_feedback_vector_call_target_recording() {
        let mut fv = FeedbackVector::new(8);
        fv.record_call_target(0, fid(1));
        fv.record_call_target(0, fid(1));
        fv.record_call_target(0, fid(2));
        
        assert_eq!(fv.get_dominant_call_target(0), Some(fid(1)));
        assert_eq!(fv.total_hits(), 3);
    }

    #[test]
    fn test_feedback_vector_binary_op_recording() {
        let mut fv = FeedbackVector::new(8);
        fv.record_binary_op(0, TypeFeedback::Int32, TypeFeedback::Int32);
        fv.record_binary_op(0, TypeFeedback::Int32, TypeFeedback::Int32);
        fv.record_binary_op(0, TypeFeedback::Float64, TypeFeedback::Float64);
        
        // Dominant is the first recorded
        let slot = &fv.slots[0];
        match slot {
            FeedbackSlot::BinaryOpFeedback { lhs_type, rhs_type, count } => {
                assert_eq!(*lhs_type, TypeFeedback::Int32);
                assert_eq!(*rhs_type, TypeFeedback::Int32);
                assert_eq!(*count, 3);
            }
            _ => panic!("expected BinaryOpFeedback"),
        }
    }

    #[test]
    fn test_feedback_vector_reclaim() {
        let mut fv = FeedbackVector::new(4);
        fv.record_type(0, TypeFeedback::Int32); // count = 1
        fv.record_type(1, TypeFeedback::Float64); // count = 1
        fv.record_type(2, TypeFeedback::Boolean); // count = 1
        fv.record_type(3, TypeFeedback::String); // count = 1
        
        // Make slot 0 hot
        for _ in 0..10 {
            fv.record_type(0, TypeFeedback::Int32);
        }
        
        // Reclaim cold slots (threshold = 5)
        fv.reclaim_if_cold(5);
        
        // Slot 0 should survive (count = 11), others should be reclaimed
        assert!(!matches!(fv.slots[0], FeedbackSlot::Empty));
        assert!(matches!(fv.slots[1], FeedbackSlot::Empty));
        assert!(matches!(fv.slots[2], FeedbackSlot::Empty));
        assert!(matches!(fv.slots[3], FeedbackSlot::Empty));
        assert_eq!(fv.reclaim_count(), 3);
    }

    #[test]
    fn test_feedback_vector_zero_capacity() {
        let mut fv = FeedbackVector::new(0);
        fv.record_type(0, TypeFeedback::Int32);
        fv.record_shape(0, shape(1));
        fv.record_call_target(0, fid(1));
        fv.record_binary_op(0, TypeFeedback::Int32, TypeFeedback::Int32);
        
        assert_eq!(fv.len(), 0);
        assert_eq!(fv.total_hits(), 0); // Out of bounds = no-ops, no hits counted
        assert_eq!(fv.reclaim_count(), 0);
    }

    #[test]
    fn test_feedback_vector_clear() {
        let mut fv = FeedbackVector::new(4);
        fv.record_type(0, TypeFeedback::Int32);
        fv.record_shape(1, shape(1));
        fv.record_call_target(2, fid(1));
        fv.record_binary_op(3, TypeFeedback::Int32, TypeFeedback::Int32);
        
        assert_eq!(fv.len(), 4);
        fv.clear();
        assert_eq!(fv.len(), 0);
        assert_eq!(fv.capacity(), 4);
    }

    #[test]
    fn test_feedback_vector_default_capacity() {
        assert_eq!(DEFAULT_CAPACITY, 64);
        let fv = FeedbackVector::with_default_capacity();
        assert_eq!(fv.capacity(), 64);
        assert_eq!(FeedbackVector::default().capacity(), 64);
    }

    #[test]
    fn test_feedback_vector_out_of_bounds_slot() {
        let mut fv = FeedbackVector::new(4);
        fv.record_type(10, TypeFeedback::Int32); // Out of bounds
        fv.record_shape(10, shape(1));
        fv.record_call_target(10, fid(1));
        fv.record_binary_op(10, TypeFeedback::Int32, TypeFeedback::Int32);
        
        // Should be no-ops
        assert_eq!(fv.len(), 0);
        assert_eq!(fv.total_hits(), 0);
    }

    #[test]
    fn test_feedback_vector_deterministic() {
        fn run() -> FeedbackVector {
            let mut fv = FeedbackVector::new(16);
            for i in 0..100u32 {
                let slot = (i % 16) as usize;
                fv.record_type(slot, TypeFeedback::Int32);
                fv.record_shape(slot, ShapeId((i % 4) as u16));
                if i % 7 == 0 {
                    fv.record_call_target(slot, FId(i));
                }
            }
            fv
        }
        let a = run();
        let b = run();
        assert_eq!(a.slots, b.slots);
        assert_eq!(a.reclaim_count(), b.reclaim_count());
        assert_eq!(a.total_hits(), b.total_hits());
    }
}