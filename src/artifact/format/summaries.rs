// Summaries section — C3 package format + P9 whole-program admission.
//
// Per BASELINE.md C3 (Package Format) and Phase 9.1 (FINAL.md §11): an
// artifact carries one canonical [`SummaryRecord`] per function plus the
// whole-program `world_hash` derived from them, and a cache hit is only valid
// when those summaries still admit *in the world they are being loaded into*.
//
// Three properties make this section load-bearing:
//
// 1. **It is optional and versioned.** The section is a self-describing
//    container (`magic | version | len | body`) appended *after* the base
//    artifact bytes, not a struct field inside them. A container written
//    before this section existed decodes exactly as it always did: no field
//    moved, no offset shifted, and a loader that finds no section simply has
//    no summaries to check. `bincode` is not self-describing, so folding the
//    section into the base struct would have forced a container version bump
//    that refuses every previously written artifact — the opposite of "old
//    manifests without it still load".
// 2. **It is canonical.** Each record is stored as the canonical TLV encoding
//    produced by `ir::summary::canonical::encode_summary_record` (sorted
//    callees, sorted facts, sorted host summaries), and the entries are sorted
//    by `func_id`. Two builds of the same program emit the same bytes in any
//    process on any machine, so a sound artifact is never refused for being
//    re-encoded.
// 3. **It is fail-closed.** Admission re-derives everything it can: each
//    record's self-hash, the whole-program world hash, the call-graph closure,
//    and every record's world verdict against the loading world. A record that
//    does not decode exactly, a world hash that is not the hash of the records
//    beside it, a callee with no record, or a summary whose declared world
//    dependencies are not satisfied — each is a refusal, never an assumption.
//    An *unrecorded* world (`WorldDeps::default()`, ABI version 0) is
//    `WorldVerdict::Unknown`, which is not admissible.

use blake3::Hasher;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

use crate::ir::facts::grammar::FuncId;
use crate::ir::summary::canonical::{
    decode_summary_record, encode_summary_record, verify_summary_record, SummaryRecord,
};
use crate::ir::summary::serialize::SummaryError;
use crate::ir::summary::transitive::SummaryPackage;
use crate::ir::summary::world_match::{
    match_summary_world, LoadingWorld, WorldRejectReason, WorldVerdict,
};

/// Version of the summaries section container. Bumped whenever the section's
/// own layout changes; an artifact written by version *n* is never decoded as
/// version *n+1*.
pub const SUMMARIES_SECTION_VERSION: u32 = 1;

/// Section magic: "JXSM" (0x4A, 0x58, 0x53, 0x4D).
pub const SUMMARIES_SECTION_MAGIC: [u8; 4] = [0x4A, 0x58, 0x53, 0x4D];

/// `magic(4) | version(4) | body_len(8)`.
const SECTION_HEADER_LEN: usize = 16;

/// One function's summary, stored as its canonical encoding.
///
/// The bytes are kept verbatim rather than re-encoded from a decoded struct so
/// that the section is byte-deterministic by construction: a decode followed by
/// an encode is the identity, and the record's own hash covers exactly these
/// bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SummarySectionEntry {
    /// The function this record describes. Duplicated from the record so a
    /// reader can index the section without decoding every entry, and checked
    /// against the record on admission.
    pub func_id: u32,
    /// `encode_summary_record` output.
    pub encoding: Vec<u8>,
}

/// The optional summaries section of an artifact: one canonical record per
/// function plus the whole-program world hash derived from them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactSummaries {
    /// [`SUMMARIES_SECTION_VERSION`].
    pub version: u32,
    /// Sorted by `func_id`, no duplicates.
    pub entries: Vec<SummarySectionEntry>,
    /// [`SummaryPackage::world_hash`] over every record and every edge.
    pub world_hash: [u8; 32],
}

impl Default for ArtifactSummaries {
    fn default() -> Self {
        // An empty section is still a *well-formed* one: its world hash is the
        // hash of the empty record set, exactly as admission re-derives it. A
        // zeroed hash here would be a section that refuses itself.
        ArtifactSummaries {
            version: SUMMARIES_SECTION_VERSION,
            entries: Vec::new(),
            world_hash: SummaryPackage::new().world_hash(),
        }
    }
}

/// Why a summaries section was refused.
///
/// Every variant is a refusal reason, never a warning: the caller declines the
/// artifact (or the cached unit) and falls back to the generic path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SummaryAdmissionError {
    /// The section itself is not a section this build can read: an unsupported
    /// version, unsorted or duplicated entries, or a record whose `func_id`
    /// disagrees with its entry.
    Malformed(String),
    /// One record's canonical bytes did not decode strictly.
    Decode {
        func_id: u32,
        error: SummaryError,
    },
    /// One record's self-hash is not the hash of its content: it was edited
    /// after it was made.
    Tampered {
        func_id: u32,
    },
    /// The recorded whole-program world hash is not the hash of the records
    /// beside it.
    StaleWorldHash {
        expected: [u8; 32],
        got: [u8; 32],
    },
    /// A callee named by the closure has no record in the package. The hash
    /// cannot cover what it cannot see, so the caller must decline.
    MissingCallee {
        func_id: u32,
        callee: u32,
    },
    /// A summary never recorded its world dependencies. Not admissible.
    WorldUnknown {
        func_id: u32,
    },
    /// A declared dependency does not match the loading world.
    WorldMismatch {
        func_id: u32,
        reason: WorldRejectReason,
    },
}

impl fmt::Display for SummaryAdmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SummaryAdmissionError::Malformed(reason) => {
                write!(f, "malformed summaries section: {reason}")
            }
            SummaryAdmissionError::Decode { func_id, error } => {
                write!(f, "summary for func {func_id} does not decode: {error}")
            }
            SummaryAdmissionError::Tampered { func_id } => {
                write!(f, "summary for func {func_id} fails its own hash")
            }
            SummaryAdmissionError::StaleWorldHash { .. } => {
                write!(f, "recorded world hash is not the hash of the summaries")
            }
            SummaryAdmissionError::MissingCallee { func_id, callee } => {
                write!(
                    f,
                    "callee {callee} of func {func_id} has no summary in the package"
                )
            }
            SummaryAdmissionError::WorldUnknown { func_id } => {
                write!(f, "summary for func {func_id} never recorded its world")
            }
            SummaryAdmissionError::WorldMismatch { func_id, reason } => {
                write!(f, "summary for func {func_id} does not match the world: {reason}")
            }
        }
    }
}

impl std::error::Error for SummaryAdmissionError {}

impl ArtifactSummaries {
    /// Build a section from one record per function.
    ///
    /// Each record is canonicalized and sealed (its `summary_hash` is set to
    /// the hash of its own content), the entries are sorted by `func_id`, and
    /// the whole-program world hash is derived from the resulting package — so
    /// a section built here is exactly the section admission re-derives.
    pub fn from_records(records: impl IntoIterator<Item = SummaryRecord>) -> Self {
        let mut package = SummaryPackage::new();
        let mut entries: Vec<SummarySectionEntry> = Vec::new();
        for mut rec in records {
            rec.canonicalize();
            rec.seal();
            entries.push(SummarySectionEntry {
                func_id: rec.func_id.0,
                encoding: encode_summary_record(&rec),
            });
            package.insert(rec);
        }
        entries.sort_by_key(|e| e.func_id);
        ArtifactSummaries {
            version: SUMMARIES_SECTION_VERSION,
            entries,
            world_hash: package.world_hash(),
        }
    }

    /// The number of functions this section carries summaries for.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Decode every record, strictly, and verify each one's self-hash.
    ///
    /// A record that does not decode exactly is a decode error, never a
    /// partially-trusted record; a record whose hash does not match its content
    /// was edited after it was made.
    pub fn records(&self) -> Result<Vec<SummaryRecord>, SummaryAdmissionError> {
        self.check_shape()?;
        let mut out = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            let rec = decode_summary_record(&entry.encoding).map_err(|error| {
                SummaryAdmissionError::Decode {
                    func_id: entry.func_id,
                    error,
                }
            })?;
            if rec.func_id.0 != entry.func_id {
                return Err(SummaryAdmissionError::Malformed(format!(
                    "entry names func {} but its record names func {}",
                    entry.func_id,
                    rec.func_id.0
                )));
            }
            verify_summary_record(&rec).map_err(|_| SummaryAdmissionError::Tampered {
                func_id: entry.func_id,
            })?;
            out.push(rec);
        }
        Ok(out)
    }

    /// Rebuild the whole-program summary package from the decoded records.
    ///
    /// The call-graph edges come from the records' own `callees`, so the
    /// package cannot disagree with the summaries it carries.
    pub fn package(&self) -> Result<SummaryPackage, SummaryAdmissionError> {
        let mut package = SummaryPackage::new();
        for rec in self.records()? {
            package.insert(rec);
        }
        Ok(package)
    }

    /// Re-derive the whole-program world hash and compare.
    pub fn verify_world_hash(&self) -> Result<(), SummaryAdmissionError> {
        let actual = self.package()?.world_hash();
        if actual != self.world_hash {
            return Err(SummaryAdmissionError::StaleWorldHash {
                expected: self.world_hash,
                got: actual,
            });
        }
        Ok(())
    }

    /// Every callee named by any record must have a record of its own: the
    /// world hash cannot cover what it cannot see.
    pub fn verify_closure(&self) -> Result<(), SummaryAdmissionError> {
        let records = self.records()?;
        let present: BTreeMap<u32, ()> = records.iter().map(|r| (r.func_id.0, ())).collect();
        for rec in &records {
            for callee in &rec.callees {
                if !present.contains_key(&callee.0) {
                    return Err(SummaryAdmissionError::MissingCallee {
                        func_id: rec.func_id.0,
                        callee: callee.0,
                    });
                }
            }
        }
        Ok(())
    }

    /// Per-function world verdicts against `world` (F6: nothing dropped).
    pub fn world_verdicts(
        &self,
        world: &LoadingWorld,
    ) -> Result<BTreeMap<FuncId, WorldVerdict>, SummaryAdmissionError> {
        Ok(self
            .records()?
            .into_iter()
            .map(|rec| {
                let verdict = match_summary_world(&rec.world, world);
                (rec.func_id, verdict)
            })
            .collect())
    }

    /// Full fail-closed admission of this section into `world`.
    ///
    /// The order is deliberate: the section's own shape first (a section this
    /// build cannot read proves nothing), then each record's self-hash (a
    /// tampered record proves nothing), then the whole-program identity, then
    /// the call-graph closure, and only then the world verdicts. Every step
    /// refuses rather than assumes.
    ///
    /// The records are decoded **once** and every later step works on the
    /// decoded set: admission is on the hit path, and re-decoding the same
    /// canonical bytes three times to reach the same verdict would be cost
    /// with no additional soundness.
    pub fn admit(&self, world: &LoadingWorld) -> Result<(), SummaryAdmissionError> {
        self.check_shape()?;
        let records = self.records()?;

        // Whole-program identity: the recorded world hash must be the hash of
        // exactly the records beside it, edges included.
        let mut package = SummaryPackage::new();
        for rec in &records {
            package.insert(rec.clone());
        }
        let actual = package.world_hash();
        if actual != self.world_hash {
            return Err(SummaryAdmissionError::StaleWorldHash {
                expected: self.world_hash,
                got: actual,
            });
        }

        // Call-graph closure: every callee named by any record must have a
        // record of its own, or the hash above cannot cover what it cannot
        // see.
        let present: BTreeMap<u32, ()> = records.iter().map(|r| (r.func_id.0, ())).collect();
        for rec in &records {
            for callee in &rec.callees {
                if !present.contains_key(&callee.0) {
                    return Err(SummaryAdmissionError::MissingCallee {
                        func_id: rec.func_id.0,
                        callee: callee.0,
                    });
                }
            }
        }

        // World verdicts, per function (F6: nothing dropped).
        for rec in &records {
            match match_summary_world(&rec.world, world) {
                WorldVerdict::Admissible => {}
                WorldVerdict::Unknown => {
                    return Err(SummaryAdmissionError::WorldUnknown {
                        func_id: rec.func_id.0,
                    })
                }
                WorldVerdict::Reject(reason) => {
                    return Err(SummaryAdmissionError::WorldMismatch {
                        func_id: rec.func_id.0,
                        reason,
                    })
                }
            }
        }
        Ok(())
    }

    /// The section's own structural invariants, checked before any decoding.
    fn check_shape(&self) -> Result<(), SummaryAdmissionError> {
        if self.version != SUMMARIES_SECTION_VERSION {
            return Err(SummaryAdmissionError::Malformed(format!(
                "unsupported section version {} (this build reads {})",
                self.version, SUMMARIES_SECTION_VERSION
            )));
        }
        let mut previous: Option<u32> = None;
        for entry in &self.entries {
            if let Some(prev) = previous {
                if entry.func_id <= prev {
                    return Err(SummaryAdmissionError::Malformed(format!(
                        "entries are not strictly sorted by func_id: {} after {}",
                        entry.func_id, prev
                    )));
                }
            }
            previous = Some(entry.func_id);
        }
        Ok(())
    }

    /// Encode as a self-describing container:
    /// `magic | version | body_len | bincode(body)`.
    pub fn encode_section(&self) -> Vec<u8> {
        encode_section(self)
    }
}

/// Encode a section as `magic | version | body_len | bincode(body)`.
pub fn encode_section(section: &ArtifactSummaries) -> Vec<u8> {
    let body = bincode::serialize(section).expect("summaries section is plain serializable data");
    let mut out = Vec::with_capacity(SECTION_HEADER_LEN + body.len());
    out.extend_from_slice(&SUMMARIES_SECTION_MAGIC);
    out.extend_from_slice(&section.version.to_le_bytes());
    out.extend_from_slice(&(body.len() as u64).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

/// Decode a section written by [`encode_section`]. Strict: bad magic, stale
/// version, truncated body and trailing bytes are all refusals.
pub fn decode_section(bytes: &[u8]) -> Result<ArtifactSummaries, String> {
    if bytes.len() < SECTION_HEADER_LEN {
        return Err("summaries section too short".into());
    }
    if bytes[0..4] != SUMMARIES_SECTION_MAGIC {
        return Err(format!(
            "invalid summaries section magic: got {:?}, expected {:?}",
            &bytes[0..4],
            SUMMARIES_SECTION_MAGIC
        ));
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != SUMMARIES_SECTION_VERSION {
        return Err(format!(
            "summaries section version mismatch: got {version}, expected {SUMMARIES_SECTION_VERSION}"
        ));
    }
    let len = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]) as usize;
    let end = len
        .checked_add(SECTION_HEADER_LEN)
        .ok_or("summaries section length overflow")?;
    if end > bytes.len() {
        return Err("summaries section body out of bounds".into());
    }
    if end != bytes.len() {
        return Err("trailing bytes after summaries section".into());
    }
    let section: ArtifactSummaries =
        bincode::deserialize(&bytes[SECTION_HEADER_LEN..end])
            .map_err(|e| format!("summaries section decode failed: {e}"))?;
    if section.version != SUMMARIES_SECTION_VERSION {
        return Err("summaries section header/body mismatch".into());
    }
    // Strict and canonical: the body must be exactly the canonical encoding of
    // the section it claims to be, so no hidden trailing bytes and no
    // re-encoding drift can slip through. `bincode` tolerates trailing bytes,
    // which is right for a bare body and wrong for one whose length is
    // declared.
    if bincode::serialize(&section)
        .map_err(|e| format!("summaries section re-encode failed: {e}"))?
        != bytes[SECTION_HEADER_LEN..end]
    {
        return Err("summaries section body is not its canonical encoding".into());
    }
    Ok(section)
}

/// Whether `bytes` begins with a summaries section. A container whose trailing
/// bytes do not carry this magic is left exactly as it was: a section is
/// additive, so its absence is not an error.
pub fn looks_like_section(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && bytes[0..4] == SUMMARIES_SECTION_MAGIC
}

// ---------------------------------------------------------------------------
// Attaching a section to an existing artifact container
//
// Two containers need the section, and they locate it differently because
// they are shaped differently:
//
// * `MetalArtifactManifest` already writes a self-describing container
//   (`magic | version | body_len | body`), so the base length is known exactly
//   and the section is simply appended after it. `take_section` splits on that
//   known boundary: there is no guessing and no false positive.
//
// * `Package` is a bare `bincode` body with no length word of its own, so the
//   section carries a *trailer* (`magic | version | body_len`) after its body.
//   `split_trailer` reads the last 16 bytes, and only treats them as a section
//   when the magic, the version, the bound and the body all check out. A
//   container written before sections existed ends in arbitrary bytes that do
//   not carry the magic, so it decodes exactly as it always did; a container
//   whose last 16 bytes happen to carry the magic by chance is refused rather
//   than silently misread — the safe direction.
// ---------------------------------------------------------------------------

/// `magic(4) | version(4) | body_len(8)`, written *after* the section body.
pub const SUMMARIES_TRAILER_LEN: usize = 16;

/// Append `section` (as a self-describing container) to `out`.
pub fn append_section(out: &mut Vec<u8>, section: &ArtifactSummaries) {
    out.extend_from_slice(&encode_section(section));
}

/// Take a section container off the end of a container whose base body ends at
/// `base_end`. `Ok(None)` means the container carries no section — which is how
/// every artifact written before sections existed decodes.
pub fn take_section(
    bytes: &[u8],
    base_end: usize,
) -> Result<Option<ArtifactSummaries>, String> {
    if base_end >= bytes.len() {
        return Ok(None);
    }
    decode_section(&bytes[base_end..]).map(Some)
}

/// Append `section` to `out` as a trailing, self-locating container:
/// `bincode(section) | magic | version | body_len`.
pub fn append_trailer(out: &mut Vec<u8>, section: &ArtifactSummaries) {
    let body = bincode::serialize(section).expect("summaries section is plain serializable data");
    out.extend_from_slice(&body);
    out.extend_from_slice(&SUMMARIES_SECTION_MAGIC);
    out.extend_from_slice(&SUMMARIES_SECTION_VERSION.to_le_bytes());
    out.extend_from_slice(&(body.len() as u64).to_le_bytes());
}

/// Split a trailing summaries container off `bytes`.
///
/// Returns `(base_len, section)`: `base_len` is the length of the bytes that
/// precede the section, so a caller decodes its own body from
/// `&bytes[..base_len]` and never has to rely on the decoder tolerating
/// trailing bytes.
pub fn split_trailer(bytes: &[u8]) -> Result<(usize, Option<ArtifactSummaries>), String> {
    if bytes.len() < SUMMARIES_TRAILER_LEN {
        return Ok((bytes.len(), None));
    }
    let trailer = &bytes[bytes.len() - SUMMARIES_TRAILER_LEN..];
    if trailer[0..4] != SUMMARIES_SECTION_MAGIC {
        // No section. This is the common case, and the only case for every
        // artifact written before sections existed.
        return Ok((bytes.len(), None));
    }
    let version = u32::from_le_bytes([trailer[4], trailer[5], trailer[6], trailer[7]]);
    if version != SUMMARIES_SECTION_VERSION {
        return Err(format!(
            "summaries section version mismatch: got {version}, expected {SUMMARIES_SECTION_VERSION}"
        ));
    }
    let body_len = u64::from_le_bytes([
        trailer[8], trailer[9], trailer[10], trailer[11], trailer[12], trailer[13], trailer[14],
        trailer[15],
    ]) as usize;
    let total = body_len
        .checked_add(SUMMARIES_TRAILER_LEN)
        .ok_or("summaries section length overflow")?;
    if total > bytes.len() {
        return Err("summaries section body out of bounds".into());
    }
    let base_len = bytes.len() - total;
    let body = &bytes[base_len..base_len + body_len];
    let section: ArtifactSummaries = bincode::deserialize(body)
        .map_err(|e| format!("summaries section decode failed: {e}"))?;
    // The frame and the body must agree on the version: a frame that says 1
    // beside a body that says something else is a section edited after it was
    // made, not a section this build can read.
    if section.version != SUMMARIES_SECTION_VERSION {
        return Err("summaries section header/body mismatch".into());
    }
    // Strict and canonical: the body must be exactly the canonical encoding of
    // the section it claims to be, so no hidden trailing bytes and no
    // re-encoding drift can slip through.
    if bincode::serialize(&section)
        .map_err(|e| format!("summaries section re-encode failed: {e}"))?
        != body
    {
        return Err("summaries section body is not its canonical encoding".into());
    }
    Ok((base_len, Some(section)))
}

/// blake3 of a section's canonical container bytes: the identity a cache index
/// or a manifest entry records for the summaries an artifact carries.
pub fn section_hash(section: &ArtifactSummaries) -> [u8; 32] {
    *Hasher::new().update(&encode_section(section)).finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::effects::EffectSummary;
    use crate::ir::summary::canonical::{SummaryExtras, SUMMARY_ENCODING_VERSION};
    use crate::ir::summary::serialize::FunctionSummary;
    use crate::ir::summary::world_match::{FpProfile, WorldDeps};
    use crate::ir::types::Type;

    fn record(id: u32, name: &str, callees: Vec<u32>) -> SummaryRecord {
        let plain = FunctionSummary {
            func_id: FuncId(id),
            name: name.to_string(),
            param_types: vec![Type::F64],
            return_type: Type::F64,
            effects: EffectSummary::pure(),
            facts: Vec::new(),
            bytecode_hash: [id as u8; 32],
            summary_hash: [0u8; 32],
        };
        let extras = SummaryExtras {
            callees: callees.into_iter().map(FuncId).collect(),
            code_size_estimate: 64,
            world: WorldDeps::current(),
        };
        SummaryRecord::from_summary(&plain, &extras)
    }

    fn world() -> LoadingWorld {
        LoadingWorld::current()
    }

    #[test]
    fn a_built_section_round_trips_byte_for_byte() {
        let section = ArtifactSummaries::from_records([
            record(1, "caller", vec![0]),
            record(0, "callee", vec![]),
        ]);
        let bytes = encode_section(&section);
        let back = decode_section(&bytes).expect("decodes");
        assert_eq!(back, section, "a section must round-trip exactly");
        // Entries are sorted by func_id, not by insertion order.
        assert_eq!(
            back.entries.iter().map(|e| e.func_id).collect::<Vec<_>>(),
            vec![0, 1]
        );
    }

    #[test]
    fn two_builds_of_the_same_summaries_emit_the_same_bytes() {
        let a = ArtifactSummaries::from_records([record(0, "f", vec![]), record(1, "g", vec![0])]);
        let b = ArtifactSummaries::from_records([record(1, "g", vec![0]), record(0, "f", vec![])]);
        assert_eq!(
            encode_section(&a),
            encode_section(&b),
            "the section is a set of records, not a sequence"
        );
        assert_eq!(a.world_hash, b.world_hash);
    }

    #[test]
    fn a_clean_section_admits() {
        let section = ArtifactSummaries::from_records([record(0, "caller", vec![1]), record(1, "callee", vec![])]);
        section.admit(&world()).expect("a sealed section admits");
        assert_eq!(section.len(), 2);
        assert!(!section.is_empty());
    }

    #[test]
    fn a_tampered_record_is_refused() {
        let section = ArtifactSummaries::from_records([record(0, "f", vec![])]);
        let mut tampered = section.clone();
        // Edit the record's payload without re-sealing it: the self-hash no
        // longer covers the content.
        tampered.entries[0].encoding[20] ^= 0xFF;
        let err = tampered.admit(&world()).expect_err("must refuse");
        assert!(
            matches!(
                err,
                SummaryAdmissionError::Decode { .. } | SummaryAdmissionError::Tampered { .. }
            ),
            "a tampered record must be refused, got {err:?}"
        );
    }

    #[test]
    fn a_stale_world_hash_is_refused() {
        let section = ArtifactSummaries::from_records([record(0, "f", vec![])]);
        let mut stale = section.clone();
        stale.world_hash = [0xAA; 32];
        assert_eq!(
            stale.admit(&world()),
            Err(SummaryAdmissionError::StaleWorldHash {
                expected: [0xAA; 32],
                got: section.world_hash,
            })
        );
    }

    #[test]
    fn a_missing_callee_is_refused() {
        // func 0 calls func 1, but only func 0 has a record.
        let section = ArtifactSummaries::from_records([record(0, "caller", vec![1])]);
        assert_eq!(
            section.admit(&world()),
            Err(SummaryAdmissionError::MissingCallee {
                func_id: 0,
                callee: 1,
            })
        );
    }

    #[test]
    fn a_cross_world_summary_is_refused() {
        let mut rec = record(0, "f", vec![]);
        rec.world = WorldDeps::current().with_host("jx_typed_array_load", [3u8; 32]);
        let section = ArtifactSummaries::from_records([rec]);
        let err = section.admit(&world()).expect_err("must refuse");
        assert!(
            matches!(err, SummaryAdmissionError::WorldMismatch { .. }),
            "a summary built against a host this world lacks must be refused, got {err:?}"
        );
        // The same summary admits once the world exposes that host summary.
        let with_host = LoadingWorld::current().with_host("jx_typed_array_load", [3u8; 32]);
        section.admit(&with_host).expect("now admissible");
    }

    #[test]
    fn an_unrecorded_world_is_not_admissible() {
        // `WorldDeps::default()` never recorded its dependencies (ABI 0).
        let mut rec = record(0, "f", vec![]);
        rec.world = WorldDeps::default();
        let section = ArtifactSummaries::from_records([rec]);
        assert_eq!(
            section.admit(&world()),
            Err(SummaryAdmissionError::WorldUnknown { func_id: 0 })
        );
    }

    #[test]
    fn a_relaxed_summary_never_admits_into_a_strict_world() {
        let mut rec = record(0, "f", vec![]);
        rec.world.fp_profile = FpProfile::Relaxed;
        let section = ArtifactSummaries::from_records([rec]);
        assert!(section.admit(&world()).is_err());
    }

    #[test]
    fn an_unrelated_functions_mismatch_does_not_discard_the_others() {
        // F6: per-function verdicts, nothing dropped.
        let mut good = record(0, "good", vec![]);
        good.world = WorldDeps::current();
        let mut bad = record(1, "bad", vec![]);
        bad.world = WorldDeps::default();
        let section = ArtifactSummaries::from_records([good, bad]);
        let verdicts = section.world_verdicts(&world()).expect("verdicts");
        assert_eq!(verdicts.len(), 2, "every function keeps its own verdict");
        assert!(verdicts[&FuncId(0)].is_admissible());
        assert!(!verdicts[&FuncId(1)].is_admissible());
    }

    #[test]
    fn the_container_is_self_describing_and_strict() {
        let section = ArtifactSummaries::from_records([record(0, "f", vec![])]);
        let bytes = encode_section(&section);
        assert!(looks_like_section(&bytes));
        assert!(!looks_like_section(b"nope"));
        // Truncated, bad magic and stale version all fail closed.
        assert!(decode_section(&bytes[..8]).is_err());
        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert!(decode_section(&bad).is_err());
        let mut stale = bytes.clone();
        stale[4] = (SUMMARIES_SECTION_VERSION - 1) as u8;
        assert!(decode_section(&stale).is_err());
        // Trailing bytes after the body are a refusal, not a hole.
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(decode_section(&extra).is_err());
    }

    #[test]
    fn a_trailer_round_trips_and_locates_the_base_body() {
        let section = ArtifactSummaries::from_records([record(0, "f", vec![])]);
        let mut bytes = b"a bare bincode body with no length word".to_vec();
        let base_len = bytes.len();
        append_trailer(&mut bytes, &section);
        let (split, back) = split_trailer(&bytes).expect("splits");
        assert_eq!(split, base_len, "the base body is located exactly");
        assert_eq!(back, Some(section));
    }

    #[test]
    fn a_container_without_a_trailer_is_left_alone() {
        // Every artifact written before sections existed looks like this.
        let bytes = b"an old container, ending in arbitrary bytes".to_vec();
        let (split, back) = split_trailer(&bytes).expect("no section is not an error");
        assert_eq!(split, bytes.len());
        assert_eq!(back, None);
    }

    #[test]
    fn a_truncated_or_overlong_trailer_is_refused() {
        let section = ArtifactSummaries::from_records([record(0, "f", vec![])]);
        let mut bytes = b"body".to_vec();
        append_trailer(&mut bytes, &section);
        // A trailer that claims more body than the buffer holds.
        let mut lying = bytes.clone();
        let n = lying.len();
        lying[n - 1] = 0xFF;
        assert!(split_trailer(&lying).is_err());
        // A stale version in the trailer.
        let mut stale = bytes.clone();
        let n = stale.len();
        stale[n - 12] = (SUMMARIES_SECTION_VERSION - 1) as u8;
        assert!(split_trailer(&stale).is_err());
        // Too short to hold a trailer at all.
        assert_eq!(split_trailer(b"abc").unwrap().1, None);
    }

    #[test]
    fn a_container_appended_section_splits_on_a_known_boundary() {
        let section = ArtifactSummaries::from_records([record(0, "f", vec![])]);
        let mut bytes = b"magic|version|len|body".to_vec();
        let base_end = bytes.len();
        append_section(&mut bytes, &section);
        assert_eq!(take_section(&bytes, base_end).unwrap(), Some(section));
        // No trailing bytes at all: the pre-sections case.
        assert_eq!(take_section(b"magic|version|len|body", 22).unwrap(), None);
        // Trailing bytes that are not a section are a refusal, not a hole.
        assert!(take_section(b"magic|version|len|bodyjunk", 22).is_err());
    }

    #[test]
    fn the_section_hash_is_content() {
        let a = ArtifactSummaries::from_records([record(0, "f", vec![])]);
        let b = ArtifactSummaries::from_records([record(0, "f", vec![])]);
        assert_eq!(section_hash(&a), section_hash(&b));
        let c = ArtifactSummaries::from_records([record(0, "g", vec![])]);
        assert_ne!(section_hash(&a), section_hash(&c));
    }

    #[test]
    fn an_empty_section_is_well_formed() {
        let section = ArtifactSummaries::default();
        assert!(section.is_empty());
        assert_eq!(section.len(), 0);
        let back = decode_section(&encode_section(&section)).expect("decodes");
        assert_eq!(back, section);
        back.admit(&world()).expect("an empty section admits");
    }

    #[test]
    fn unsorted_entries_are_refused_before_anything_is_decoded() {
        let mut section = ArtifactSummaries::from_records([record(0, "a", vec![]), record(1, "b", vec![])]);
        section.entries.reverse();
        let err = section.admit(&world()).expect_err("must refuse");
        assert!(
            matches!(err, SummaryAdmissionError::Malformed(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn a_record_whose_entry_names_another_function_is_refused() {
        let mut section = ArtifactSummaries::from_records([record(0, "f", vec![])]);
        section.entries[0].func_id = 7;
        let err = section.records().expect_err("must refuse");
        assert!(
            matches!(err, SummaryAdmissionError::Malformed(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn the_encoding_version_is_the_one_this_build_reads() {
        let section = ArtifactSummaries::from_records([record(0, "f", vec![])]);
        let rec = &section.records().expect("decodes")[0];
        assert_eq!(
            decode_summary_record(&encode_summary_record(rec))
                .expect("decodes")
                .func_id,
            rec.func_id
        );
        assert_eq!(SUMMARY_ENCODING_VERSION, 2);
    }
}