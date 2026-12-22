//! FunctionSummary serialization — the C3 package-format payload for one unit.
//!
//! `FunctionSummary` is plain data (all fields serde-serializable), so it
//! round-trips through bincode into the artifact format. The `summary_hash`
//! field is computed over all *other* fields (see `deps::compute_summary_hash`)
//! and is verified on load — a mismatch means the artifact was tampered with
//! or produced against a different world (F6).

use crate::ir::facts::grammar::{Fact, FuncId};
use crate::ir::types::Type;
use crate::ir::pcssa::effects::EffectSummary;
use serde::{Serialize, Deserialize};

/// Serialized interprocedural summary of one function (FINAL.md §2.3).
///
/// The DORADD Phase-1a footprint travels inside [`EffectSummary::footprint`]:
/// the explicit read/write region sets (backing-lease half-open byte
/// intervals, element-index intervals, lease metadata, field slots, static
/// property keys, whole-property sets) plus the world epoch they were
/// computed against. It is declarative — no reorder or invalidation rule
/// reads it yet — and it defaults to [`Footprint::unknown`], which overlaps
/// everything and proves nothing, so a summary that never computed one
/// behaves exactly as it did before the field existed.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FunctionSummary {
    pub func_id: FuncId,
    pub name: String,
    pub param_types: Vec<Type>,
    pub return_type: Type,
    pub effects: EffectSummary,
    pub facts: Vec<Fact>,
    pub bytecode_hash: [u8; 32],
    pub summary_hash: [u8; 32],
}

/// Failure modes of summary decoding / integrity checking.
///
/// The variants after `Decode` are the strict canonical decoder's diagnostics
/// (`canonical.rs`): a summary that does not decode *exactly* is refused rather
/// than partially trusted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SummaryError {
    Decode(String),
    HashMismatch,
    /// The buffer ended in the middle of a field.
    Truncated {
        at: usize,
        need: usize,
        have: usize,
    },
    /// Bytes were left over after the record: the payload was edited.
    TrailingBytes {
        extra: usize,
    },
    /// A field carried a different tag than the one being read.
    TagMismatch {
        expected: String,
        got: String,
    },
    /// A length prefix overflowed `usize`.
    LengthOverflow,
    /// A variant tag outside the closed set of the encoding.
    UnknownVariant(String),
    /// A string field was not valid UTF-8.
    BadUtf8,
    /// The encoding version is not the one this build reads.
    UnsupportedVersion(u32),
}

impl std::fmt::Display for SummaryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SummaryError::Decode(s) => write!(f, "decode error: {}", s),
            SummaryError::HashMismatch => write!(f, "summary hash mismatch"),
            SummaryError::Truncated { at, need, have } => {
                write!(f, "truncated at {}: need {}, have {}", at, need, have)
            }
            SummaryError::TrailingBytes { extra } => {
                write!(f, "trailing bytes after record: {}", extra)
            }
            SummaryError::TagMismatch { expected, got } => {
                write!(f, "field tag mismatch: expected {}, got {}", expected, got)
            }
            SummaryError::LengthOverflow => write!(f, "length prefix overflow"),
            SummaryError::UnknownVariant(v) => write!(f, "unknown variant: {}", v),
            SummaryError::BadUtf8 => write!(f, "invalid utf-8 in string field"),
            SummaryError::UnsupportedVersion(v) => {
                write!(f, "unsupported summary encoding version: {}", v)
            }
        }
    }
}

impl std::error::Error for SummaryError {}

/// Serialize a summary to its canonical bincode form (artifact payload).
pub fn serialize_summary(summary: &FunctionSummary) -> Vec<u8> {
    bincode::serialize(summary).expect("FunctionSummary is plain data")
}

/// Decode a summary from bytes. Does NOT verify `summary_hash` — callers
/// compare against `deps::compute_summary_hash` and report
/// `SummaryError::HashMismatch` on disagreement.
pub fn deserialize_summary(bytes: &[u8]) -> Result<FunctionSummary, SummaryError> {
    bincode::deserialize(bytes).map_err(|e| SummaryError::Decode(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::ids::ValueId;

    #[test]
    fn test_summary_serialization() {
        let summary = FunctionSummary {
            func_id: FuncId(1),
            name: "test".to_string(),
            param_types: vec![Type::I32 { range: None }],
            return_type: Type::I32 { range: None },
            effects: EffectSummary::pure(),
            facts: vec![Fact::ExactInteger(ValueId(1))],
            bytecode_hash: [0u8; 32],
            summary_hash: [1u8; 32],
        };
        let bytes = serialize_summary(&summary);
        let decoded = deserialize_summary(&bytes).unwrap();
        assert_eq!(summary, decoded);
    }

    #[test]
    fn test_deserialize_garbage_is_decode_error() {
        let err = deserialize_summary(&[0xff, 0x00, 0x13]).unwrap_err();
        assert!(matches!(err, SummaryError::Decode(_)));
    }

    // ---- DORADD Phase 1a: the footprint field on the summary ----

    /// A summary whose effects carry a computed footprint.
    fn summary_with_footprint() -> FunctionSummary {
        use crate::ir::pcssa::effects::{
            emit_declared_footprint, FootprintRegion, LeaseInterval,
        };
        use crate::ir::pcssa::ids::ValueId;
        let facts = vec![
            Fact::NonNull(ValueId(1)),
            Fact::StableBacking(ValueId(1)),
            Fact::OwnDataProperty(
                ValueId(1),
                crate::ir::pcssa::effects::PropertyKey::Static(4),
            ),
        ];
        let reads = vec![
            FootprintRegion::Lease(LeaseInterval {
                base: ValueId(1),
                start: 0,
                end: 64,
            }),
            FootprintRegion::Prop {
                base: ValueId(1),
                key: 4,
            },
        ];
        let writes = vec![FootprintRegion::Lease(LeaseInterval {
            base: ValueId(1),
            start: 8,
            end: 16,
        })];
        let fp = emit_declared_footprint(&reads, &writes, &facts, 7);
        FunctionSummary {
            func_id: FuncId(3),
            name: "kernel".to_string(),
            param_types: vec![Type::F64],
            return_type: Type::F64,
            effects: EffectSummary::pure().with_footprint(fp),
            facts,
            bytecode_hash: [9u8; 32],
            summary_hash: [0u8; 32],
        }
    }

    #[test]
    fn the_footprint_field_round_trips_through_bincode() {
        let summary = summary_with_footprint();
        assert!(summary.effects.has_known_footprint());
        let bytes = serialize_summary(&summary);
        let decoded = deserialize_summary(&bytes).expect("decodes");
        assert_eq!(summary, decoded);
        assert!(decoded.effects.has_known_footprint());
    }

    #[test]
    fn the_default_footprint_is_the_unknown_one() {
        // `EffectSummary::pure()` — what every producer that has not
        // computed a footprint installs — carries the fail-closed default.
        let summary = FunctionSummary {
            func_id: FuncId(1),
            name: "test".to_string(),
            param_types: vec![Type::I32 { range: None }],
            return_type: Type::I32 { range: None },
            effects: EffectSummary::pure(),
            facts: vec![Fact::ExactInteger(ValueId(1))],
            bytecode_hash: [0u8; 32],
            summary_hash: [1u8; 32],
        };
        assert!(summary.effects.footprint.is_unknown());
    }
}
