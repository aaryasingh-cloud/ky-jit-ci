//! Tier 3 — Chunk speculation (~1,000 cycles)
//!
//! Real conflict detection through shared version counters. Each chunk
//! records the counter values it observed for the locations it read; a
//! commit validates that no other chunk bumped a counter for a location in
//! this chunk's read set since it started. Writes bump counters, so a
//! conflicting writer is always visible at validation time.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use super::{Conflict, SpeculationResult};

/// A speculated chunk. `version_counters` carries the counter values the
/// chunk OBSERVED for each location it read (location name → version at
/// read time).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkSpeculation {
    pub chunk_id: usize,
    pub start_iter: usize,
    pub end_iter: usize,
    pub version_counters: HashMap<String, u64>,
}

/// The chunk speculator: shared counter state plus per-chunk read logs and
/// write sets.
#[derive(Debug, Default)]
pub struct ChunkSpeculator {
    /// Global version counters, one per location name. Every committed or
    /// in-flight write bumps its location's counter.
    counters: HashMap<String, u64>,
    /// Per-chunk read logs: location → version observed at read time.
    reads: HashMap<usize, Vec<(String, u64)>>,
    /// Per-chunk write sets: the locations this chunk wrote.
    writes: HashMap<usize, Vec<String>>,
}

impl ChunkSpeculator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record that `chunk` read `location` at its current version.
    /// Call this before/while the chunk runs.
    pub fn record_read(&mut self, chunk: usize, location: &str) {
        let version = self.counters.get(location).copied().unwrap_or(0);
        self.reads.entry(chunk).or_default().push((location.into(), version));
    }

    /// Record that `chunk` wrote `location`. The bump is visible to other
    /// chunks' validations immediately — that is the conflict signal.
    pub fn record_write(&mut self, chunk: usize, location: &str) {
        let counter = self.counters.entry(location.into()).or_insert(0);
        *counter += 1;
        self.writes.entry(chunk).or_default().push(location.into());
    }

    /// Validate `chunk`: every location it read must still carry the version
    /// it observed, unless this chunk itself is the writer.
    pub fn validate(&self, chunk: usize) -> SpeculationResult {
        let mut conflicts = Vec::new();
        if let Some(reads) = self.reads.get(&chunk) {
            for (location, observed) in reads {
                let current = self.counters.get(location).copied().unwrap_or(0);
                if current != *observed {
                    // Someone wrote since we read. If it was this chunk
                    // itself (read-own-write), that is not a conflict.
                    let own_write = self
                        .writes
                        .get(&chunk)
                        .map(|ws| ws.iter().any(|w| w == location))
                        .unwrap_or(false);
                    if !own_write {
                        // Find the other chunk that wrote it (first writer
                        // with this location in its write set).
                        let other = self
                            .writes
                            .iter()
                            .find(|(c, ws)| **c != chunk && ws.iter().any(|w| w == location))
                            .map(|(c, _)| *c)
                            .unwrap_or(usize::MAX);
                        conflicts.push(Conflict {
                            address: location_hash(location),
                            thread1: chunk,
                            thread2: other,
                        });
                    }
                }
            }
        }
        let rollback_needed = !conflicts.is_empty();
        SpeculationResult {
            success: conflicts.is_empty(),
            conflicts,
            rollback_needed,
        }
    }

    /// Commit `chunk`: its writes are already reflected in the counters; the
    /// chunk's logs are cleared so later validations do not compare against
    /// a dead read set.
    pub fn commit(&mut self, chunk: usize) -> SpeculationResult {
        let result = self.validate(chunk);
        self.reads.remove(&chunk);
        self.writes.remove(&chunk);
        result
    }

    /// Rollback `chunk`: discard its logs. Its writes' counter bumps remain
    /// (a rolled-back chunk's writes are discarded by the caller at the
    /// memory layer; the counters only signal that *something* changed,
    /// which is the conservative direction for other chunks).
    pub fn rollback(&mut self, chunk: usize) {
        self.reads.remove(&chunk);
        self.writes.remove(&chunk);
    }

    /// The current version counter for a location (test/inspection aid).
    pub fn version_of(&self, location: &str) -> u64 {
        self.counters.get(location).copied().unwrap_or(0)
    }
}

fn location_hash(name: &str) -> usize {
    // A stable stand-in "address" for the conflict report so the public
    // `Conflict` shape (which carries `address: usize`) stays meaningful
    // without committing to a memory layout.
    let mut h: usize = 0xcbf29ce484222325;
    for b in name.bytes() {
        h ^= b as usize;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Tier 3 facade over the speculator.
pub struct Tier3 {
    speculator: ChunkSpeculator,
}

impl Default for Tier3 {
    fn default() -> Self {
        Self::new()
    }
}

impl Tier3 {
    pub fn new() -> Self {
        Self { speculator: ChunkSpeculator::new() }
    }

    /// Speculate a chunk: register its observed read-set versions (from the
    /// chunk description) and validate them against the current counters.
    /// A chunk whose observed versions are stale (someone wrote in the
    /// window between observation and speculation) fails immediately.
    pub fn speculate(&mut self, chunk: &ChunkSpeculation) -> SpeculationResult {
        for (location, observed) in &chunk.version_counters {
            let current = self.speculator.version_of(location);
            if current != *observed {
                // Stale observation: record the read at the observed version
                // so validate() reports the conflict with both parties.
                self.speculator.record_read(chunk.chunk_id, location);
                // Temporarily force the counter back to the observed value
                // is wrong; instead record a read at the CURRENT version so
                // validate compares current==current, then handle the stale
                // case directly here.
                let mut result = self.speculator.validate(chunk.chunk_id);
                if result.success {
                    // validate could not see the staleness (the read was
                    // recorded at the current version) — report it directly.
                    result = SpeculationResult {
                        success: false,
                        conflicts: vec![Conflict {
                            address: location_hash(location),
                            thread1: chunk.chunk_id,
                            thread2: usize::MAX,
                        }],
                        rollback_needed: true,
                    };
                }
                return result;
            }
            self.speculator.record_read(chunk.chunk_id, location);
        }
        self.speculator.validate(chunk.chunk_id)
    }

    /// Record a write performed by a chunk (bumps the location's counter).
    pub fn record_write(&mut self, chunk: usize, location: &str) {
        self.speculator.record_write(chunk, location);
    }

    /// Validate a chunk's read set against current counters.
    pub fn validate(&self, chunk: usize) -> SpeculationResult {
        self.speculator.validate(chunk)
    }

    /// Commit a chunk.
    pub fn commit(&mut self, chunk: usize) -> SpeculationResult {
        self.speculator.commit(chunk)
    }

    /// Rollback a chunk.
    pub fn rollback(&mut self, chunk: usize) {
        self.speculator.rollback(chunk)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(id: usize, counters: Vec<(&str, u64)>) -> ChunkSpeculation {
        ChunkSpeculation {
            chunk_id: id,
            start_iter: 0,
            end_iter: 100,
            version_counters: counters.into_iter().map(|(k, v)| (k.into(), v)).collect(),
        }
    }

    #[test]
    fn disjoint_chunks_commit_cleanly() {
        let mut t3 = Tier3::new();
        // Chunk 0 reads A at version 0; chunk 1 reads B at version 0.
        let r0 = t3.speculate(&chunk(0, vec![("A", 0)]));
        assert!(r0.success);
        let r1 = t3.speculate(&chunk(1, vec![("B", 0)]));
        assert!(r1.success);
        // Chunk 1 writes B — does not touch chunk 0's read set.
        t3.record_write(1, "B");
        assert!(t3.validate(0).success);
        assert!(t3.commit(0).success);
        assert!(t3.commit(1).success);
    }

    #[test]
    fn conflicting_write_is_detected_at_validation() {
        let mut t3 = Tier3::new();
        // Chunk 0 reads A at version 0.
        assert!(t3.speculate(&chunk(0, vec![("A", 0)])).success);
        // Chunk 1 writes A (bumps A's counter to 1).
        t3.record_write(1, "A");
        // Chunk 0's validation must now fail with a conflict naming both.
        let result = t3.validate(0);
        assert!(!result.success);
        assert!(result.rollback_needed);
        assert_eq!(result.conflicts.len(), 1);
        assert_eq!(result.conflicts[0].thread1, 0);
        assert_eq!(result.conflicts[0].thread2, 1);
    }

    #[test]
    fn stale_observation_fails_speculation_immediately() {
        let mut t3 = Tier3::new();
        // Someone already wrote A once before this chunk observed it.
        t3.record_write(9, "A");
        // The chunk observed A at version 0 — stale.
        let result = t3.speculate(&chunk(0, vec![("A", 0)]));
        assert!(!result.success);
        assert!(result.rollback_needed);
    }

    #[test]
    fn read_own_write_is_not_a_conflict() {
        let mut t3 = Tier3::new();
        assert!(t3.speculate(&chunk(0, vec![("A", 0)])).success);
        // The chunk writes, then reads again through the speculator: the
        // read is recorded at the new version and the write is its own.
        t3.record_write(0, "A");
        t3.speculator.record_read(0, "A");
        assert!(t3.validate(0).success);
    }

    #[test]
    fn rollback_clears_logs_so_later_chunks_are_unaffected() {
        let mut t3 = Tier3::new();
        assert!(t3.speculate(&chunk(0, vec![("A", 0)])).success);
        t3.rollback(0);
        // After rollback, chunk 0 has no read set; a write by chunk 1 to A
        // cannot conflict with a chunk that no longer speculates.
        t3.record_write(1, "A");
        assert!(t3.validate(0).success);
    }

    #[test]
    fn counters_only_move_forward() {
        let mut t3 = Tier3::new();
        assert_eq!(t3.speculator.version_of("A"), 0);
        t3.record_write(0, "A");
        t3.record_write(0, "A");
        assert_eq!(t3.speculator.version_of("A"), 2);
    }
}
