// JX-IR Background Marker — Phase 11 (Post-M5)
// Incremental background marking for concurrent GC.
// Works with trustworthy stack maps (Phase B3 complete).

use crate::gc::generational::{GcHeap, ObjectHeader, GcInfo, MarkPhase, Marker, INITIAL_SCAN_RATE, MIN_SCAN_RATE, MAX_SCAN_RATE};
use std::collections::{HashSet, VecDeque};
use std::time::Instant;

/// A GC reference (raw pointer to object header)
pub type GcRef = *mut ObjectHeader;

/// Background marker for incremental marking
pub struct BackgroundMarker {
    /// Worklist of gray objects to trace
    worklist: VecDeque<GcRef>,
    /// Set of marked objects (for fast lookup)
    marked: HashSet<usize>, // Store as usize for HashSet
    /// Marking phase
    phase: MarkPhase,
    /// Bytes scanned in current increment
    scanned_bytes: usize,
    /// Total objects marked
    objects_marked: usize,
    /// Scan rate (bytes/second)
    bytes_per_sec: f64,
    /// Number of slices completed
    slices: u64,
    /// Whether marking is complete
    complete: bool,
}

impl BackgroundMarker {
    /// Create a new background marker
    pub fn new() -> Self {
        Self {
            worklist: VecDeque::new(),
            marked: HashSet::new(),
            phase: MarkPhase::Idle,
            scanned_bytes: 0,
            objects_marked: 0,
            bytes_per_sec: INITIAL_SCAN_RATE,
            slices: 0,
            complete: true, // Initially complete (no work to do)
        }
    }

    /// Start a new marking cycle with the given roots
    pub fn start_cycle(&mut self, roots: &[GcRef]) {
        self.worklist.clear();
        self.marked.clear();
        self.phase = MarkPhase::Marking;
        self.scanned_bytes = 0;
        self.objects_marked = 0;
        self.complete = false;

        // Seed worklist with roots
        for &root in roots {
            if !root.is_null() {
                self.mark_gray(root);
            }
        }
    }

    /// Mark an object as gray (reachable, not yet traced)
    fn mark_gray(&mut self, obj: GcRef) {
        if obj.is_null() {
            return;
        }
        let key = obj as usize;
        if self.marked.insert(key) {
            self.worklist.push_back(obj);
            // Mark the object header
            unsafe {
                (*obj).gc_info.marked = true;
                (*obj).gc_info.gray = true;
            }
        }
    }

    /// Perform one incremental marking step with a byte budget
    pub fn mark_incremental(&mut self, heap: &mut GcHeap, budget: usize) -> MarkStats {
        if self.phase != MarkPhase::Marking || self.complete {
            return MarkStats {
                objects_marked: 0,
                remaining: self.worklist.len(),
            };
        }

        let started = Instant::now();
        let mut scanned = 0usize;
        let mut objects_marked_this_slice = 0;

        while scanned < budget {
            let Some(obj) = self.worklist.pop_front() else {
                // Worklist empty - check for ephemerons/weak refs that may add more work
                if self.resolve_ephemerons(heap) {
                    continue; // More work added, continue
                }
                // No more work - marking complete
                self.complete = true;
                self.phase = MarkPhase::Idle;
                break;
            };

            scanned += self.scan_object(obj, heap);
            objects_marked_this_slice += 1;
        }

        let elapsed = started.elapsed();
        self.scanned_bytes += scanned;
        self.objects_marked += objects_marked_this_slice;
        self.slices += 1;

        // Update scan rate
        if elapsed.as_secs_f64() > 0.0 && scanned > 0 {
            let measured = (scanned as f64 / elapsed.as_secs_f64()).clamp(MIN_SCAN_RATE, MAX_SCAN_RATE);
            self.bytes_per_sec = if self.slices == 1 {
                measured
            } else {
                self.bytes_per_sec * 0.5 + measured * 0.5
            };
        }

        MarkStats {
            objects_marked: objects_marked_this_slice,
            remaining: self.worklist.len(),
        }
    }

    /// Scan a single gray object, marking its references
    fn scan_object(&mut self, obj: GcRef, heap: &mut GcHeap) -> usize {
        unsafe {
            (*obj).gc_info.gray = false; // Now black (traced)
        }

        let size = heap.object_size(obj);
        let layout = heap.slot_layout(obj);

        match layout {
            crate::gc::generational::SlotLayout::Fields { count } => {
                let shape = heap.shape(unsafe { (*obj).shape_id });
                for i in 0..count {
                    if !crate::gc::generational::GcHeap::slot_is_reference(shape, i) {
                        continue;
                    }
                    let slot = heap.slot_at(obj, i);
                    let target = unsafe { *slot };
                    if heap.is_heap_object(target) {
                        self.mark_gray(target);
                    }
                }
            }
            crate::gc::generational::SlotLayout::Elements { len, kind } => {
                if crate::gc::generational::elem_kind_holds_references_pub(kind) {
                    for i in 0..len {
                        let slot = heap.slot_at(obj, i);
                        let target = unsafe { *slot };
                        if heap.is_heap_object(target) {
                            self.mark_gray(target);
                        }
                    }
                }
            }
        }

        size
    }

    /// Resolve ephemerons - may add more work to the worklist
    fn resolve_ephemerons(&mut self, heap: &mut GcHeap) -> bool {
        let mut added_work = false;

        // Collect ephemeron data first to avoid borrow conflicts
        let mut ephemeron_data = Vec::new();
        for e in &mut heap.ephemerons {
            if !e.resolved {
                ephemeron_data.push((e.key, e.value));
            }
        }

        for (key, value) in ephemeron_data {
            if !key.is_null() && heap.is_heap_object(key) {
                // Check if key is marked
                let key_marked = unsafe { (*key).gc_info.marked };
                if key_marked {
                    // Key is live - mark value
                    if !value.is_null() && heap.is_heap_object(value) {
                        self.mark_gray(value);
                        added_work = true;
                    }
                    // Mark as resolved - need to find the ephemeron again
                    for e in &mut heap.ephemerons {
                        if e.key == key && !e.resolved {
                            e.resolved = true;
                            break;
                        }
                    }
                }
            } else {
                // Key is dead or not a heap object - ephemeron resolved, value not kept alive
                for e in &mut heap.ephemerons {
                    if e.key == key && !e.resolved {
                        e.resolved = true;
                        break;
                    }
                }
            }
        }

        added_work
    }

    /// Check if marking is complete
    pub fn is_complete(&self) -> bool {
        self.complete
    }

    /// Get current phase
    pub fn phase(&self) -> MarkPhase {
        self.phase
    }

    /// Get total objects marked
    pub fn objects_marked(&self) -> usize {
        self.objects_marked
    }

    /// Get current worklist size
    pub fn worklist_size(&self) -> usize {
        self.worklist.len()
    }

    /// Get measured scan rate (bytes/sec)
    pub fn scan_rate(&self) -> f64 {
        self.bytes_per_sec
    }

    /// Reset for next cycle
    pub fn reset(&mut self) {
        self.worklist.clear();
        self.marked.clear();
        self.phase = MarkPhase::Idle;
        self.scanned_bytes = 0;
        self.objects_marked = 0;
        self.complete = false;
    }
}

impl Default for BackgroundMarker {
    fn default() -> Self {
        Self::new()
    }
}

/// Statistics from a marking increment
#[derive(Debug, Clone, Copy)]
pub struct MarkStats {
    pub objects_marked: usize,
    pub remaining: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gc::generational::{GcHeap, GcConfig};

    #[test]
    fn test_background_marker_creation() {
        let marker = BackgroundMarker::new();
        assert_eq!(marker.phase(), MarkPhase::Idle);
        assert!(marker.is_complete());
        assert_eq!(marker.worklist_size(), 0);
    }

    #[test]
    fn test_background_incremental() {
        let config = GcConfig::default();
        let mut heap = GcHeap::new(config);
        let mut marker = BackgroundMarker::new();

        // Allocate some objects
        let mut roots = Vec::new();
        for _ in 0..10 {
            let obj = heap.allocate(32, 1, 0);
            roots.push(obj);
        }

        // Start marking cycle
        marker.start_cycle(&roots);
        assert_eq!(marker.phase(), MarkPhase::Marking);
        assert!(!marker.is_complete());

        // Perform incremental marking with budget
        let stats = marker.mark_incremental(&mut heap, 1024);
        assert!(stats.objects_marked > 0 || stats.remaining > 0);

        // Continue until complete
        while !marker.is_complete() {
            let stats = marker.mark_incremental(&mut heap, 1024);
            if stats.objects_marked == 0 && stats.remaining == 0 {
                break;
            }
        }

        assert!(marker.is_complete());
        assert_eq!(marker.phase(), MarkPhase::Idle);
    }

    #[test]
    fn test_mark_stats_budget_respected() {
        let config = GcConfig::default();
        let mut heap = GcHeap::new(config);
        let mut marker = BackgroundMarker::new();

        // Allocate a larger object graph
        let mut roots = Vec::new();
        for _ in 0..100 {
            let obj = heap.allocate(64, 1, 0);
            roots.push(obj);
        }

        marker.start_cycle(&roots);

        // Small budget should only process a few objects
        let stats = marker.mark_incremental(&mut heap, 64); // Very small budget
        assert!(stats.objects_marked <= 10); // Should respect budget
    }
}