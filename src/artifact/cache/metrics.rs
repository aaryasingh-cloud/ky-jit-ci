// Cache metrics — P9 evidence harness (BASELINE.md Phase 9 gate).
//
// The gate asks for numbers, not adjectives: *cold* (write + read), *warm*
// (hit), *total* time, hit rate, and memory-budget enforcement, measured over
// a fixed corpus. Those numbers only mean something if the cache itself
// records them, so this module is the cache's own instrumentation.
//
// Three rules keep the instrumentation honest:
//
// 1. **Read-only from outside.** A caller takes a snapshot with
//    [`crate::artifact::cache::ArtifactCache::metrics`]; there is no setter and
//    no way to adjust a counter. A metric that a caller could edit is not a
//    measurement.
// 2. **Every operation is classified.** A `get` is a hit or a miss, never
//    both and never neither, so `hits + misses == gets` holds by construction
//    and the hit rate is a fraction of measured work rather than a claim.
// 3. **Refusals are counted where they happen.** A put that the budget
//    refuses is recorded as a refusal naming the resource that refused it, so
//    "the budget is enforced" is a counter and not an inference from a test.
//
// What is persisted, and what is not (P9 cross-process gate):
//
// The **event record** is persisted with the cache directory — the offline
// selection decisions (M4), the retirements and reclamations the reclamation
// ledger performed, and the budget refusals. Those are facts about the
// *artifact set*, which outlives any process that touched it: a build that
// selected three variants and skipped two made that decision once, and a
// cache opened by the next process must still be able to say so.
//
// The **operation counts and timings** are deliberately *not* persisted. A
// timing measures one process's use of the cache; folding yesterday's
// latencies into today's snapshot would make a cold run and a warm run
// incomparable, which is the property the corpus harness pins. So a reopened
// cache continues the event record and starts its own clock.

use std::collections::BTreeMap;
use std::time::Duration;

use crate::artifact::selection::SelectionPlan;

/// One measured cache operation.
///
/// The variants are the operations the P9 gate names: a whole-program
/// write/read (`Put`/`Get`) and a per-unit write/read (`PutUnit`/`GetUnit`).
/// A `Get` is further classified by its outcome, so a timing bucket never
/// mixes hits with misses — a warm hit and a cold miss have different costs
/// and averaging them would hide both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheOp {
    /// A whole-program package written to the cache.
    Put,
    /// A whole-program package read back, and admitted.
    GetHit,
    /// A whole-program package read back, and refused for any reason.
    GetMiss,
    /// One native unit written to the cache.
    PutUnit,
    /// One native unit read back, and admitted.
    GetUnitHit,
    /// One native unit read back, and refused for any reason.
    GetUnitMiss,
}

/// Which memory budget refused a put.
///
/// The two budgets are independent and both are enforced on the write path:
/// a cache can be full in bytes while it still has unit slots left, and vice
/// versa. Naming the resource in the refusal is what makes a budget failure
/// diagnosable instead of a generic "cache full".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetResource {
    /// The byte budget ([`crate::artifact::cache::ArtifactCache::max_size_bytes`]).
    Bytes,
    /// The unit-count budget ([`crate::artifact::cache::ArtifactCache::max_units`]).
    Units,
}

impl BudgetResource {
    /// The name this resource is reported under.
    pub fn name(self) -> &'static str {
        match self {
            BudgetResource::Bytes => "bytes",
            BudgetResource::Units => "units",
        }
    }
}

impl std::fmt::Display for BudgetResource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Timing and count for one class of operation.
///
/// `count` operations totalling `total_ns` nanoseconds, with `max_ns` kept
/// separately because a single slow operation is a different problem from a
/// uniformly slow path and an average hides it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct OpMetrics {
    /// How many operations of this class were recorded.
    pub count: u64,
    /// Total wall-clock nanoseconds across all of them.
    pub total_ns: u64,
    /// The slowest single operation, in nanoseconds.
    pub max_ns: u64,
}

impl OpMetrics {
    /// Record one operation's duration.
    pub fn record(&mut self, elapsed: Duration) {
        let ns = elapsed.as_nanos() as u64;
        self.count = self.count.saturating_add(1);
        self.total_ns = self.total_ns.saturating_add(ns);
        if ns > self.max_ns {
            self.max_ns = ns;
        }
    }

    /// Mean nanoseconds per operation, or zero when nothing was recorded.
    pub fn mean_ns(&self) -> u64 {
        if self.count == 0 {
            0
        } else {
            self.total_ns / self.count
        }
    }

    /// Mean microseconds per operation — the unit a report reads better in.
    pub fn mean_us(&self) -> f64 {
        self.mean_ns() as f64 / 1_000.0
    }

    /// Total microseconds across every recorded operation.
    pub fn total_us(&self) -> f64 {
        self.total_ns as f64 / 1_000.0
    }
}

/// A snapshot of everything the cache has measured.
///
/// Taken by [`crate::artifact::cache::ArtifactCache::metrics`]. The counters
/// are cumulative for the life of the cache handle; the gauges (`size_bytes`,
/// `unit_count`, …) are read at snapshot time so a report always describes the
/// cache as it is, not as it was when the last operation finished.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CacheMetrics {
    /// Whole-program writes.
    pub put: OpMetrics,
    /// Whole-program reads that were admitted.
    pub get_hit: OpMetrics,
    /// Whole-program reads that were refused.
    pub get_miss: OpMetrics,
    /// Per-unit writes.
    pub unit_put: OpMetrics,
    /// Per-unit reads that were admitted.
    pub unit_hit: OpMetrics,
    /// Per-unit reads that were refused.
    pub unit_miss: OpMetrics,

    /// Whole-program reads attempted (`get_hit.count + get_miss.count`).
    pub gets: u64,
    /// Whole-program reads admitted.
    pub hits: u64,
    /// Whole-program reads refused.
    pub misses: u64,
    /// Per-unit reads attempted.
    pub unit_gets: u64,
    /// Per-unit reads admitted.
    pub unit_hits: u64,
    /// Per-unit reads refused.
    pub unit_misses: u64,

    /// Puts refused by the byte budget.
    pub refused_bytes: u64,
    /// Puts refused by the unit-count budget.
    pub refused_units: u64,
    /// Live units retired to make room (eviction), staged but not freed.
    pub evictions: u64,
    /// Objects staged for reclamation by any route: eviction, invalidation,
    /// dependency change or explicit removal.
    pub retired_objects: u64,
    /// Objects actually freed by a reclamation step.
    pub reclaimed_objects: u64,
    /// Bytes actually freed by a reclamation step.
    pub reclaimed_bytes: u64,

    /// Bytes the cache currently accounts for.
    pub size_bytes: u64,
    /// Live (un-retired) native units currently recorded.
    pub unit_count: usize,
    /// The byte budget in force.
    pub max_size_bytes: u64,
    /// The unit-count budget in force.
    pub max_units: usize,
    /// Package entries currently in the index.
    pub entries: usize,
    /// Objects retired and waiting to be freed.
    pub pending_reclamation: usize,

    /// Offline profile-guided selection passes recorded (M4). A selection is
    /// a *build* decision, so it is counted separately from every cache
    /// operation: it reads no cache entry and it admits nothing.
    pub selection_plans: u64,
    /// Candidates the selection chose, across every recorded pass.
    pub selection_selected: u64,
    /// Candidates the selection skipped, across every recorded pass.
    pub selection_skipped: u64,
    /// The code-size budget of the most recent recorded pass.
    pub selection_budget_bytes: u64,
    /// Code bytes the most recent recorded pass committed.
    pub selection_selected_bytes: u64,
    /// Why candidates were skipped, counted by reason *kind* — the words
    /// before the first `(` or `: `, so two refusals that differ only in
    /// their numbers count together and the histogram stays bounded.
    pub selection_skip_reasons: BTreeMap<String, u64>,
}

impl CacheMetrics {
    /// Whole-program hit rate: admitted reads over reads attempted.
    ///
    /// Zero when nothing was read, which is the honest answer rather than a
    /// division by zero dressed up as a perfect score.
    pub fn hit_rate(&self) -> f64 {
        if self.gets == 0 {
            0.0
        } else {
            self.hits as f64 / self.gets as f64
        }
    }

    /// Per-unit hit rate, over the per-unit path only.
    pub fn unit_hit_rate(&self) -> f64 {
        if self.unit_gets == 0 {
            0.0
        } else {
            self.unit_hits as f64 / self.unit_gets as f64
        }
    }

    /// Hit rate across both paths, which is the number a load reports.
    pub fn overall_hit_rate(&self) -> f64 {
        let total = self.gets + self.unit_gets;
        if total == 0 {
            0.0
        } else {
            (self.hits + self.unit_hits) as f64 / total as f64
        }
    }

    /// Reads attempted across both paths.
    pub fn total_gets(&self) -> u64 {
        self.gets + self.unit_gets
    }

    /// Reads admitted across both paths.
    pub fn total_hits(&self) -> u64 {
        self.hits + self.unit_hits
    }

    /// Fraction of the byte budget currently accounted for.
    pub fn byte_utilization(&self) -> f64 {
        if self.max_size_bytes == 0 {
            0.0
        } else {
            self.size_bytes as f64 / self.max_size_bytes as f64
        }
    }

    /// Fraction of the unit budget currently in use.
    pub fn unit_utilization(&self) -> f64 {
        if self.max_units == 0 {
            0.0
        } else {
            self.unit_count as f64 / self.max_units as f64
        }
    }

    /// Total puts refused by either budget.
    pub fn total_refusals(&self) -> u64 {
        self.refused_bytes + self.refused_units
    }

    /// The stable bucket a skip reason counts under: the words before the
    /// first `(` or `: `, so "below hit threshold (5 < 10)" and "below hit
    /// threshold (900 < 1000)" are the same kind of refusal.
    pub fn skip_reason_kind(reason: &str) -> String {
        let cut = reason
            .find(" (")
            .into_iter()
            .chain(reason.find(": "))
            .min();
        match cut {
            Some(at) => reason[..at].to_string(),
            None => reason.to_string(),
        }
    }

    /// Every candidate a recorded selection pass accounted for.
    pub fn selection_candidates(&self) -> u64 {
        self.selection_selected + self.selection_skipped
    }

    /// How many candidates were skipped for a reason of this kind, matched as
    /// a substring so a caller can ask for `"code-size budget exceeded"`
    /// without reproducing the numbers inside the reason.
    pub fn selection_skip_reason(&self, needle: &str) -> u64 {
        self.selection_skip_reasons
            .iter()
            .filter(|(kind, _)| kind.contains(needle))
            .map(|(_, count)| *count)
            .sum()
    }

    /// Whether the most recent selection pass fit the budget it ran under.
    /// True when no pass was recorded: nothing was committed, so nothing
    /// overran.
    pub fn selection_within_budget(&self) -> bool {
        self.selection_plans == 0 || self.selection_selected_bytes <= self.selection_budget_bytes
    }

    /// One line of plain text summarising the counters, for a log or a report.
    pub fn summary(&self) -> String {
        format!(
            "gets={} hits={} misses={} hit_rate={:.4} unit_gets={} unit_hits={} \
             unit_misses={} unit_hit_rate={:.4} put={} put_mean_us={:.1} \
             hit_mean_us={:.1} miss_mean_us={:.1} refused_bytes={} refused_units={} \
             evictions={} retired={} reclaimed={} reclaimed_bytes={} \
             size_bytes={} units={} max_bytes={} max_units={} pending={} \
              selection_plans={} selection_selected={} selection_skipped={} \
              selection_budget={} selection_bytes={}",
            self.gets,
            self.hits,
            self.misses,
            self.hit_rate(),
            self.unit_gets,
            self.unit_hits,
            self.unit_misses,
            self.unit_hit_rate(),
            self.put.count,
            self.put.mean_us(),
            self.get_hit.mean_us(),
            self.get_miss.mean_us(),
            self.refused_bytes,
            self.refused_units,
            self.evictions,
            self.retired_objects,
            self.reclaimed_objects,
            self.reclaimed_bytes,
            self.size_bytes,
            self.unit_count,
            self.max_size_bytes,
            self.max_units,
            self.pending_reclamation,
            self.selection_plans,
            self.selection_selected,
            self.selection_skipped,
            self.selection_budget_bytes,
            self.selection_selected_bytes,
        )
    }
}

/// The mutable half of the instrumentation, held behind a lock by the cache.
///
/// A caller never sees this type: it is write-side only, and the read side is
/// the [`CacheMetrics`] snapshot above. Keeping the two apart is what makes
/// "exposed read-only" true rather than a comment.
#[derive(Debug, Default)]
pub struct CacheMetricsRecorder {
    inner: CacheMetrics,
}

impl CacheMetricsRecorder {
    /// An empty recorder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one operation and its duration.
    pub fn record(&mut self, op: CacheOp, elapsed: Duration) {
        match op {
            // A put is timed and counted, but it is not a read: the hit rate
            // stays a fraction of reads attempted.
            CacheOp::Put => self.inner.put.record(elapsed),
            CacheOp::GetHit => {
                self.inner.get_hit.record(elapsed);
                self.inner.gets = self.inner.gets.saturating_add(1);
                self.inner.hits = self.inner.hits.saturating_add(1);
            }
            CacheOp::GetMiss => {
                self.inner.get_miss.record(elapsed);
                self.inner.gets = self.inner.gets.saturating_add(1);
                self.inner.misses = self.inner.misses.saturating_add(1);
            }
            CacheOp::PutUnit => self.inner.unit_put.record(elapsed),
            CacheOp::GetUnitHit => {
                self.inner.unit_hit.record(elapsed);
                self.inner.unit_gets = self.inner.unit_gets.saturating_add(1);
                self.inner.unit_hits = self.inner.unit_hits.saturating_add(1);
            }
            CacheOp::GetUnitMiss => {
                self.inner.unit_miss.record(elapsed);
                self.inner.unit_gets = self.inner.unit_gets.saturating_add(1);
                self.inner.unit_misses = self.inner.unit_misses.saturating_add(1);
            }
        }
    }

    /// Record a put refused by a named budget.
    pub fn record_refusal(&mut self, resource: BudgetResource) {
        match resource {
            BudgetResource::Bytes => self.inner.refused_bytes = self.inner.refused_bytes.saturating_add(1),
            BudgetResource::Units => self.inner.refused_units = self.inner.refused_units.saturating_add(1),
        }
    }

    /// Record one live unit retired to make room.
    pub fn record_eviction(&mut self) {
        self.inner.evictions = self.inner.evictions.saturating_add(1);
    }

    /// Record one object staged for reclamation.
    pub fn record_retirement(&mut self) {
        self.inner.retired_objects = self.inner.retired_objects.saturating_add(1);
    }

    /// Record the objects and bytes a reclamation step actually freed.
    pub fn record_reclamation(&mut self, objects: u64, bytes: u64) {
        self.inner.reclaimed_objects = self.inner.reclaimed_objects.saturating_add(objects);
        self.inner.reclaimed_bytes = self.inner.reclaimed_bytes.saturating_add(bytes);
    }

    /// Record one offline profile-guided selection plan (M4).
    ///
    /// This is the only way a selection reaches the metrics, and it records
    /// the *decision*, never an admission: the counts say how many variants
    /// the plan chose and how many it refused, the byte figures describe the
    /// pass that just ran, and the reason histogram says why the refusals
    /// happened. Nothing recorded here can make a later read a hit.
    pub fn record_selection(&mut self, plan: &SelectionPlan) {
        self.inner.selection_plans = self.inner.selection_plans.saturating_add(1);
        self.inner.selection_selected =
            self.inner.selection_selected.saturating_add(plan.selected.len() as u64);
        self.inner.selection_skipped =
            self.inner.selection_skipped.saturating_add(plan.skipped.len() as u64);
        self.inner.selection_budget_bytes = plan.budget_bytes as u64;
        self.inner.selection_selected_bytes = plan.selected_code_bytes as u64;
        for justification in &plan.skipped {
            *self
                .inner
                .selection_skip_reasons
                .entry(CacheMetrics::skip_reason_kind(&justification.reason))
                .or_insert(0) += 1;
        }
    }

    /// Stamp the gauges that are only knowable at snapshot time.
    pub fn stamp_gauges(&mut self, gauges: CacheGauges) {
        self.inner.size_bytes = gauges.size_bytes;
        self.inner.unit_count = gauges.unit_count;
        self.inner.max_size_bytes = gauges.max_size_bytes;
        self.inner.max_units = gauges.max_units;
        self.inner.entries = gauges.entries;
        self.inner.pending_reclamation = gauges.pending_reclamation;
    }

    /// The cumulative event record as it stands.
    ///
    /// Only the events that describe the artifact set travel: a selection
    /// decision, a retirement, a reclamation, a budget refusal. The operation
    /// counts and timings stay behind — see the module comment.
    pub fn persisted(&self) -> PersistedMetrics {
        PersistedMetrics {
            refused_bytes: self.inner.refused_bytes,
            refused_units: self.inner.refused_units,
            evictions: self.inner.evictions,
            retired_objects: self.inner.retired_objects,
            reclaimed_objects: self.inner.reclaimed_objects,
            reclaimed_bytes: self.inner.reclaimed_bytes,
            selection_plans: self.inner.selection_plans,
            selection_selected: self.inner.selection_selected,
            selection_skipped: self.inner.selection_skipped,
            selection_budget_bytes: self.inner.selection_budget_bytes,
            selection_selected_bytes: self.inner.selection_selected_bytes,
            selection_skip_reasons: self.inner.selection_skip_reasons.clone(),
        }
    }

    /// Fold a persisted record into this recorder.
    ///
    /// Counts add; the two "most recent pass" figures and the reason
    /// histogram are taken from the record, because they describe the last
    /// decision the cache directory saw rather than this process's.
    pub fn adopt(&mut self, persisted: &PersistedMetrics) {
        let m = &mut self.inner;
        m.refused_bytes = m.refused_bytes.saturating_add(persisted.refused_bytes);
        m.refused_units = m.refused_units.saturating_add(persisted.refused_units);
        m.evictions = m.evictions.saturating_add(persisted.evictions);
        m.retired_objects = m.retired_objects.saturating_add(persisted.retired_objects);
        m.reclaimed_objects = m
            .reclaimed_objects
            .saturating_add(persisted.reclaimed_objects);
        m.reclaimed_bytes = m.reclaimed_bytes.saturating_add(persisted.reclaimed_bytes);
        m.selection_plans = m.selection_plans.saturating_add(persisted.selection_plans);
        m.selection_selected = m
            .selection_selected
            .saturating_add(persisted.selection_selected);
        m.selection_skipped = m
            .selection_skipped
            .saturating_add(persisted.selection_skipped);
        m.selection_budget_bytes = persisted.selection_budget_bytes;
        m.selection_selected_bytes = persisted.selection_selected_bytes;
        for (reason, count) in &persisted.selection_skip_reasons {
            *m.selection_skip_reasons
                .entry(reason.clone())
                .or_insert(0) += count;
        }
    }

    /// The read-only snapshot.
    pub fn snapshot(&self) -> CacheMetrics {
        self.inner.clone()
    }
}

/// The live gauges a snapshot is stamped with.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheGauges {
    /// Bytes the cache currently accounts for.
    pub size_bytes: u64,
    /// Live native units currently recorded.
    pub unit_count: usize,
    /// The byte budget in force.
    pub max_size_bytes: u64,
    /// The unit-count budget in force.
    pub max_units: usize,
    /// Package entries currently in the index.
    pub entries: usize,
    /// Objects retired and waiting to be freed.
    pub pending_reclamation: usize,
}

/// The cumulative event record, persisted beside the cache index.
///
/// The P9 gate asks that a cache opened by a *second process* still be able
/// to say what the first one did: which variants an offline profile chose and
/// why it refused the rest, how many objects the reclamation ledger retired
/// and actually freed, and which budget refused what. Those are facts about
/// the artifact set, so they are written to disk with it.
///
/// The operation counts and timings are deliberately absent. They measure one
/// process's use of the cache, and persisting them would make a cold run and
/// a warm run incomparable — the property the corpus harness pins.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PersistedMetrics {
    /// Puts refused by the byte budget.
    pub refused_bytes: u64,
    /// Puts refused by the unit-count budget.
    pub refused_units: u64,
    /// Live units retired to make room (eviction), staged but not freed.
    pub evictions: u64,
    /// Objects staged for reclamation by any route.
    pub retired_objects: u64,
    /// Objects actually freed by a reclamation step.
    pub reclaimed_objects: u64,
    /// Bytes actually freed by a reclamation step.
    pub reclaimed_bytes: u64,
    /// Offline profile-guided selection passes recorded.
    pub selection_plans: u64,
    /// Candidates the selection chose, across every recorded pass.
    pub selection_selected: u64,
    /// Candidates the selection skipped, across every recorded pass.
    pub selection_skipped: u64,
    /// The code-size budget of the most recent recorded pass.
    pub selection_budget_bytes: u64,
    /// Code bytes the most recent recorded pass committed.
    pub selection_selected_bytes: u64,
    /// Why candidates were skipped, counted by reason kind.
    pub selection_skip_reasons: BTreeMap<String, u64>,
}

/// The file the event record is persisted to, beside `index.bin`.
pub const METRICS_FILE: &str = "metrics.bin";

/// Magic and format version of the persisted event record.
///
/// A record written by any other format — older, newer, or not one of ours —
/// carries a different magic and is refused rather than interpreted.
pub const METRICS_MAGIC: &[u8; 8] = b"JXCMETv1";

/// The header: `METRICS_MAGIC` (8) + payload length (8, little-endian).
pub const METRICS_HEADER_LEN: usize = 16;

/// The trailer: a digest over everything before it.
pub const METRICS_FOOTER_LEN: usize = 32;

/// Bytes a record costs beside its payload.
pub const METRICS_OVERHEAD: usize = METRICS_HEADER_LEN + METRICS_FOOTER_LEN;

/// Encode the event record for disk.
///
/// The layout is `magic || length || payload || digest`, and the digest covers
/// the magic, the length *and* the payload — so a flipped byte anywhere in the
/// body, a swapped length and a truncated write are all detectable. When the
/// cache carries an authentication key the digest is keyed, which makes the
/// record tamper-*evident* rather than merely integrity-checked; an open cache
/// gets an unkeyed digest, which still catches corruption.
pub fn encode_persisted(persisted: &PersistedMetrics, key: Option<&[u8; 32]>) -> Option<Vec<u8>> {
    let payload = bincode::serialize(persisted).ok()?;
    let mut out = Vec::with_capacity(METRICS_OVERHEAD + payload.len());
    out.extend_from_slice(METRICS_MAGIC);
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&payload);
    let digest = digest(&out, key);
    out.extend_from_slice(&digest);
    Some(out)
}

/// Decode a persisted event record.
///
/// Fail-closed: anything that does not verify — a missing magic, a length
/// that does not match the bytes present, a digest that does not cover them,
/// or a body this build cannot interpret — yields `None`. A cache that cannot
/// substantiate its numbers reports zero of them rather than numbers it
/// cannot stand behind.
pub fn decode_persisted(bytes: &[u8], key: Option<&[u8; 32]>) -> Option<PersistedMetrics> {
    if bytes.len() < METRICS_OVERHEAD {
        return None;
    }
    if &bytes[..8] != METRICS_MAGIC {
        return None;
    }
    let len = u64::from_le_bytes(bytes[8..METRICS_HEADER_LEN].try_into().ok()?) as usize;
    // A length longer than the bytes present is a truncated write; a shorter
    // one is trailing garbage. Either way the record is not what it claims.
    // The arithmetic is checked because the length is attacker-controlled: a
    // huge one must be a refusal, never an overflow.
    let expected_len = METRICS_HEADER_LEN
        .checked_add(len)?
        .checked_add(METRICS_FOOTER_LEN)?;
    if bytes.len() != expected_len {
        return None;
    }
    let body = &bytes[..METRICS_HEADER_LEN + len];
    let expected: [u8; 32] = bytes[METRICS_HEADER_LEN + len..].try_into().ok()?;
    if digest(body, key) != expected {
        return None;
    }
    bincode::deserialize(&bytes[METRICS_HEADER_LEN..METRICS_HEADER_LEN + len]).ok()
}

/// The digest over `covered`, keyed when the cache authenticates.
fn digest(covered: &[u8], key: Option<&[u8; 32]>) -> [u8; 32] {
    let mut hasher = match key {
        Some(k) => blake3::Hasher::new_keyed(k),
        None => blake3::Hasher::new(),
    };
    hasher.update(covered);
    *hasher.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifact::format::{NativeVariant, TargetFeatures, UnwindInfo};

    fn ns(n: u64) -> Duration {
        Duration::from_nanos(n)
    }

    #[test]
    fn a_hit_and_a_miss_are_both_gets_and_never_the_same_one() {
        let mut rec = CacheMetricsRecorder::new();
        rec.record(CacheOp::GetHit, ns(100));
        rec.record(CacheOp::GetMiss, ns(300));
        let m = rec.snapshot();
        assert_eq!(m.gets, 2, "both reads are counted as reads");
        assert_eq!(m.hits, 1);
        assert_eq!(m.misses, 1);
        assert_eq!(m.hits + m.misses, m.gets, "the classification is exhaustive");
        assert_eq!(m.hit_rate(), 0.5);
        assert_eq!(m.get_hit.mean_ns(), 100);
        assert_eq!(m.get_miss.max_ns, 300, "the slow read is kept, not averaged away");
    }

    #[test]
    fn a_put_is_not_a_read() {
        let mut rec = CacheMetricsRecorder::new();
        rec.record(CacheOp::Put, ns(50));
        rec.record(CacheOp::PutUnit, ns(50));
        let m = rec.snapshot();
        assert_eq!(m.gets, 0, "writing is not reading");
        assert_eq!(m.total_gets(), 0);
        assert_eq!(m.put.count, 1);
        assert_eq!(m.unit_put.count, 1);
        assert_eq!(m.hit_rate(), 0.0, "nothing read is a zero rate, not a perfect one");
    }

    #[test]
    fn the_two_paths_are_counted_separately_and_together() {
        let mut rec = CacheMetricsRecorder::new();
        rec.record(CacheOp::GetHit, ns(1));
        rec.record(CacheOp::GetUnitHit, ns(1));
        rec.record(CacheOp::GetUnitMiss, ns(1));
        let m = rec.snapshot();
        assert_eq!(m.hit_rate(), 1.0);
        assert_eq!(m.unit_hit_rate(), 0.5);
        assert_eq!(m.overall_hit_rate(), 2.0 / 3.0);
        assert_eq!(m.total_gets(), 3);
        assert_eq!(m.total_hits(), 2);
    }

    #[test]
    fn a_refusal_names_the_resource_that_refused_it() {
        let mut rec = CacheMetricsRecorder::new();
        rec.record_refusal(BudgetResource::Bytes);
        rec.record_refusal(BudgetResource::Units);
        rec.record_refusal(BudgetResource::Units);
        let m = rec.snapshot();
        assert_eq!(m.refused_bytes, 1);
        assert_eq!(m.refused_units, 2);
        assert_eq!(m.total_refusals(), 3);
        assert_eq!(BudgetResource::Bytes.name(), "bytes");
        assert_eq!(BudgetResource::Units.to_string(), "units");
    }

    #[test]
    fn reclamation_is_counted_in_objects_and_bytes() {
        let mut rec = CacheMetricsRecorder::new();
        rec.record_retirement();
        rec.record_retirement();
        rec.record_eviction();
        rec.record_reclamation(2, 4096);
        let m = rec.snapshot();
        assert_eq!(m.retired_objects, 2);
        assert_eq!(m.evictions, 1);
        assert_eq!(m.reclaimed_objects, 2);
        assert_eq!(m.reclaimed_bytes, 4096);
    }

    #[test]
    fn gauges_are_stamped_at_snapshot_time() {
        let mut rec = CacheMetricsRecorder::new();
        rec.stamp_gauges(CacheGauges {
            size_bytes: 1024,
            unit_count: 3,
            max_size_bytes: 4096,
            max_units: 8,
            entries: 2,
            pending_reclamation: 1,
        });
        let m = rec.snapshot();
        assert_eq!(m.byte_utilization(), 0.25);
        assert_eq!(m.unit_utilization(), 3.0 / 8.0);
        assert_eq!(m.entries, 2);
        assert_eq!(m.pending_reclamation, 1);
        assert!(m.summary().contains("hit_rate=0.0000"));
    }

    #[test]
    fn an_empty_recorder_reports_zeroes_rather_than_panicking() {
        let m = CacheMetricsRecorder::new().snapshot();
        assert_eq!(m.put.mean_ns(), 0);
        assert_eq!(m.hit_rate(), 0.0);
        assert_eq!(m.unit_hit_rate(), 0.0);
        assert_eq!(m.overall_hit_rate(), 0.0);
        assert_eq!(m.byte_utilization(), 0.0);
        assert_eq!(m.unit_utilization(), 0.0);
        // No selection ran, so nothing was selected and nothing overran.
        assert_eq!(m.selection_plans, 0);
        assert_eq!(m.selection_candidates(), 0);
        assert!(m.selection_within_budget());
        assert_eq!(m.selection_skip_reason("code-size budget exceeded"), 0);
    }

    /// A variant of `code_len` bytes for `func_id` — the shape selection
    /// reads, with the fields selection never looks at filled in plainly.
    fn variant(func_id: u32, code_len: usize) -> NativeVariant {
        NativeVariant {
            func_id,
            bytecode_hash: [func_id as u8; 32],
            summary_hashes: Vec::new(),
            target_features: TargetFeatures {
                arch: "x86_64".to_string(),
                features: Vec::new(),
            },
            abi_fingerprint: [0; 32],
            code: vec![0x90; code_len],
            relocations: Vec::new(),
            stack_maps: Vec::new(),
            unwind_info: UnwindInfo {
                func_id,
                frame_size: 0,
                spill_map: Default::default(),
                gc_ref_offsets: Vec::new(),
                continuation_links: Vec::new(),
            },
        }
    }

    #[test]
    fn a_selection_plan_is_exposed_as_counts_and_reasons() {
        use crate::artifact::selection::{CorpusHitProfile, ProfileKey, DEFAULT_MIN_HITS};

        // Two candidates the corpus ran, one it never ran.
        let corpus = CorpusHitProfile {
            entries: vec![(ProfileKey::FuncId(0), 5_000), (ProfileKey::FuncId(1), 20)],
        };
        let available: Vec<NativeVariant> =
            (0..3).map(|f| variant(f, 64)).collect();
        let plan = crate::artifact::selection::selection_from_corpus(
            &corpus,
            &available,
            64,
            DEFAULT_MIN_HITS,
        );
        assert_eq!(plan.selected.len(), 1);
        assert_eq!(plan.skipped.len(), 2);

        let mut rec = CacheMetricsRecorder::new();
        rec.record_selection(&plan);
        let m = rec.snapshot();
        assert_eq!(m.selection_plans, 1);
        assert_eq!(m.selection_selected, 1);
        assert_eq!(m.selection_skipped, 2);
        assert_eq!(m.selection_candidates(), 3, "the plan accounts for every candidate");
        assert_eq!(m.selection_budget_bytes, 64);
        assert_eq!(m.selection_selected_bytes, 64);
        assert!(m.selection_within_budget());
        // Reasons are counted by kind, so the numbers inside a reason do not
        // split the histogram.
        assert_eq!(m.selection_skip_reason("code-size budget exceeded"), 1);
        assert_eq!(m.selection_skip_reason("no profile data"), 1);
        assert_eq!(
            m.selection_skip_reasons.keys().cloned().collect::<Vec<_>>(),
            vec![
                "code-size budget exceeded".to_string(),
                "no profile data".to_string()
            ],
            "the histogram is bounded by the kinds, not by the reasons"
        );
        assert!(m.summary().contains("selection_selected=1"), "{}", m.summary());
        assert!(m.summary().contains("selection_budget=64"), "{}", m.summary());

        // A second pass accumulates the counts and restates the budget.
        rec.record_selection(&plan);
        let twice = rec.snapshot();
        assert_eq!(twice.selection_plans, 2);
        assert_eq!(twice.selection_selected, 2);
        assert_eq!(twice.selection_skipped, 4);
        assert_eq!(twice.selection_skip_reason("code-size budget exceeded"), 2);
    }

    #[test]
    fn a_reason_kind_drops_the_numbers_that_make_reasons_differ() {
        assert_eq!(
            CacheMetrics::skip_reason_kind("below hit threshold (5 < 10)"),
            "below hit threshold"
        );
        assert_eq!(
            CacheMetrics::skip_reason_kind("below hit threshold (900 < 1000)"),
            "below hit threshold"
        );
        assert_eq!(
            CacheMetrics::skip_reason_kind(
                "code-size budget exceeded (64 + 64 > 64 bytes): justified by the corpus"
            ),
            "code-size budget exceeded"
        );
        assert_eq!(
            CacheMetrics::skip_reason_kind("no profile data: the corpus never ran this function"),
            "no profile data"
        );
        assert_eq!(CacheMetrics::skip_reason_kind("plain reason"), "plain reason");
    }

    #[test]
    fn a_selection_is_not_a_read_and_cannot_move_a_hit_rate() {
        use crate::artifact::selection::{CorpusHitProfile, ProfileKey, DEFAULT_MIN_HITS};

        let mut rec = CacheMetricsRecorder::new();
        rec.record(CacheOp::GetHit, ns(10));
        let corpus = CorpusHitProfile {
            entries: vec![(ProfileKey::FuncId(0), 1)],
        };
        let plan = crate::artifact::selection::selection_from_corpus(
            &corpus,
            &[variant(0, 8)],
            1 << 20,
            DEFAULT_MIN_HITS,
        );
        rec.record_selection(&plan);

        let m = rec.snapshot();
        assert_eq!(m.gets, 1, "a selection reads nothing");
        assert_eq!(m.hits, 1);
        assert_eq!(m.hit_rate(), 1.0);
        assert_eq!(m.selection_selected, 1);
    }

    // -----------------------------------------------------------------------
    // The persisted event record
    // -----------------------------------------------------------------------

    /// A recorder with one of every event the record carries.
    fn with_events() -> CacheMetricsRecorder {
        let mut rec = CacheMetricsRecorder::new();
        rec.record_refusal(BudgetResource::Bytes);
        rec.record_refusal(BudgetResource::Units);
        rec.record_eviction();
        rec.record_retirement();
        rec.record_retirement();
        rec.record_reclamation(2, 4096);
        rec
    }

    #[test]
    fn the_record_carries_events_and_leaves_timings_behind() {
        let mut rec = with_events();
        rec.record(CacheOp::Put, ns(10));
        rec.record(CacheOp::GetHit, ns(20));

        let persisted = rec.persisted();
        assert_eq!(persisted.refused_bytes, 1);
        assert_eq!(persisted.refused_units, 1);
        assert_eq!(persisted.evictions, 1);
        assert_eq!(persisted.retired_objects, 2);
        assert_eq!(persisted.reclaimed_objects, 2);
        assert_eq!(persisted.reclaimed_bytes, 4096);
        assert_eq!(persisted.selection_plans, 0);
        // The operation counts and timings are this process's, not the
        // artifact set's: they do not travel.
        let snapshot = rec.snapshot();
        assert_eq!(snapshot.put.count, 1);
        assert_eq!(snapshot.gets, 1);
    }

    #[test]
    fn a_record_round_trips_through_its_own_encoding() {
        let mut rec = with_events();
        rec.record_selection(&selection_plan());
        let persisted = rec.persisted();

        let bytes = encode_persisted(&persisted, None).expect("encode");
        let back = decode_persisted(&bytes, None).expect("decode");
        assert_eq!(back, persisted, "the record survives the round trip exactly");
        assert_eq!(back.selection_plans, 1);
        assert_eq!(
            back.selection_skip_reasons.values().copied().sum::<u64>(),
            1,
            "the one skipped candidate keeps its reason"
        );
    }

    #[test]
    fn adopting_a_record_continues_the_counting_rather_than_replacing_it() {
        let mut first = with_events();
        first.record_selection(&selection_plan());
        let bytes = encode_persisted(&first.persisted(), None).unwrap();

        // A second process: it did one retirement of its own, then folded in
        // what the first one left on disk.
        let mut second = with_events();
        second.adopt(&decode_persisted(&bytes, None).unwrap());

        let m = second.snapshot();
        assert_eq!(m.retired_objects, 4, "both processes' retirements are counted");
        assert_eq!(m.reclaimed_objects, 4);
        assert_eq!(m.refused_bytes, 2);
        // `second` recorded NO selection of its own (`with_events` records
        // refusals/evictions/retirements/reclamations only), so the fold
        // contributes exactly the first process's one plan — 1, not 2. The
        // plan is still there, which is what this asserts.
        assert_eq!(m.selection_plans, 1, "the plan the first process recorded is still there");
        assert_eq!(m.selection_selected, 1);

        // …and the counting really *continues*: give the second process a plan
        // of its own before folding the first one in, and the two add up.
        let mut third = with_events();
        third.record_selection(&selection_plan());
        third.adopt(&decode_persisted(&bytes, None).unwrap());
        let t = third.snapshot();
        assert_eq!(t.selection_plans, 2, "this process's plan plus the adopted one");
        assert_eq!(t.selection_selected, 2);
        assert_eq!(t.retired_objects, 4);
    }

    #[test]
    fn a_truncated_record_is_refused_rather_than_half_read() {
        let bytes = encode_persisted(&with_events().persisted(), None).unwrap();
        for cut in [
            0usize,
            8,
            METRICS_HEADER_LEN,
            METRICS_OVERHEAD,
            bytes.len() - 1,
        ] {
            assert!(
                decode_persisted(&bytes[..cut], None).is_none(),
                "a record cut to {cut} bytes is not a record"
            );
        }
        // Trailing garbage is not a longer record either.
        let mut extended = bytes.clone();
        extended.push(0);
        assert!(decode_persisted(&extended, None).is_none());
    }

    #[test]
    fn a_flipped_byte_anywhere_is_refused() {
        let bytes = encode_persisted(&with_events().persisted(), None).unwrap();
        for i in 0..bytes.len() {
            let mut tampered = bytes.clone();
            tampered[i] ^= 0xFF;
            assert!(
                decode_persisted(&tampered, None).is_none(),
                "byte {i} is covered by the digest"
            );
        }
    }

    #[test]
    fn a_foreign_magic_is_refused() {
        let mut bytes = encode_persisted(&with_events().persisted(), None).unwrap();
        bytes[0] = b'X';
        assert!(decode_persisted(&bytes, None).is_none());
    }

    #[test]
    fn a_length_that_cannot_describe_these_bytes_is_refused() {
        let bytes = encode_persisted(&with_events().persisted(), None).unwrap();
        // The length field is attacker-controlled, so the arithmetic that
        // consumes it is checked: a lying length is a refusal, never an
        // overflow and never a panic.
        for bogus in [u64::MAX, u32::MAX as u64, bytes.len() as u64 + 1, 1] {
            let mut lying = bytes.clone();
            lying[8..METRICS_HEADER_LEN].copy_from_slice(&bogus.to_le_bytes());
            assert!(
                decode_persisted(&lying, None).is_none(),
                "a record claiming {bogus} payload bytes is not this record"
            );
        }
    }

    #[test]
    fn a_keyed_record_is_refused_to_a_cache_without_the_key() {
        let key = [0x11; 32];
        let bytes = encode_persisted(&with_events().persisted(), Some(&key)).unwrap();
        assert!(
            decode_persisted(&bytes, None).is_none(),
            "a record signed for an authenticated cache is not readable by an open one"
        );
        assert!(
            decode_persisted(&bytes, Some(&[0x22; 32])).is_none(),
            "and not by one holding a different key"
        );
        assert!(decode_persisted(&bytes, Some(&key)).is_some());
    }

    /// A one-candidate selection plan with one skipped candidate.
    fn selection_plan() -> SelectionPlan {
        use crate::artifact::selection::{CorpusHitProfile, ProfileKey, DEFAULT_MIN_HITS};
        let corpus = CorpusHitProfile {
            entries: vec![(ProfileKey::FuncId(0), 1_000_000)],
        };
        crate::artifact::selection::selection_from_corpus(
            &corpus,
            &[variant(0, 8), variant(1, 8)],
            1 << 20,
            DEFAULT_MIN_HITS,
        )
    }
}