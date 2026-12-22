//! Canonical serialization of a function summary — BASELINE Phase 9.1 (FINAL.md §11).
//!
//! The artifact format (C3) carries one summary per function, and a cache hit
//! is only valid on a *complete* world-manifest match. That makes the summary
//! encoding load-bearing: two builds of the same program must produce the same
//! bytes in any process on any machine, or a sound artifact is refused (or
//! worse, an unsound one admitted).
//!
//! Three rules make the encoding canonical:
//!
//! 1. **Length-prefixed, tagged fields.** Every field is
//!    `tag_len | tag | payload_len | payload`, so no concatenation of two
//!    different field sequences can collide, and no field can be confused with
//!    its neighbour.
//! 2. **No `HashMap` order ever reaches the bytes.** Every collection is a
//!    `BTreeMap`/`BTreeSet`, or is sorted before it is written. Facts are
//!    sorted by their own canonical encoding, so the *set* of facts — not the
//!    order the producer happened to emit them in — is what gets hashed.
//! 3. **Fixed-width integers.** `usize` is encoded as `u64` explicitly, so the
//!    encoding does not change with the pointer width of the builder.
//!
//! The decoder is strict: it rejects truncated input, unknown variant tags,
//! tag mismatches and trailing bytes. A summary that does not decode exactly
//! is a decode error, never a partially-trusted record.

use super::serialize::{FunctionSummary, SummaryError};
use super::world_match::WorldDeps;
use crate::ir::facts::grammar::{Fact, FuncId};
use crate::ir::pcssa::effects::{
    AtomicOrdering, EffectSummary, Footprint, FootprintRegion, FootprintTable, LeaseInterval,
    Location, LocationSet, PropertyKey,
};
use crate::ir::pcssa::ids::{InstId, ValueId};
use crate::ir::types::{ElemKind, FunctionTarget, Type};
use crate::ssa::braun::ShapeId;
use std::collections::BTreeSet;

/// Version of the canonical summary encoding. Bumped whenever a field is added,
/// removed or re-tagged: an artifact written by version *n* is never decoded as
/// version *n+1*.
///
/// Version 2 (DORADD Phase 1a) adds the explicit R/W `footprint` to the
/// encoded effects payload. A version-1 artifact is refused whole
/// (`SummaryError::UnsupportedVersion`) rather than decoded with a default
/// footprint: a silently-defaulted footprint is the unknown one, which is
/// safe, but a record whose *other* fields were re-tagged under it is not,
/// and the version tag is what tells the two apart.
pub const SUMMARY_ENCODING_VERSION: u32 = 2;

/// Domain separator of the per-record content hash. Changing it changes every
/// summary hash, which is the point: a hash computed under a different rule is
/// a different hash.
pub const SUMMARY_HASH_DOMAIN: &[u8] = b"jx-summary-record-v1";

/// The extra per-function facts an artifact carries that the plain
/// [`FunctionSummary`] does not: the call-graph edges, the code-size estimate
/// and the world the summary was built against.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SummaryExtras {
    /// Direct call targets (sorted + deduplicated on encode).
    pub callees: Vec<FuncId>,
    /// Estimated native code size in bytes for this function's variant.
    pub code_size_estimate: u64,
    /// The world this summary was built against.
    pub world: WorldDeps,
}

/// The serialized, proof-carrying summary of one function (FINAL.md §2.3).
///
/// This is the artifact payload: everything a loader needs to decide whether a
/// cached native variant may be reused for this function, and everything the
/// independent verifier needs to re-derive that decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SummaryRecord {
    pub func_id: FuncId,
    pub name: String,
    /// Argument types (the signature half of the summary).
    pub param_types: Vec<Type>,
    /// Result type.
    pub return_type: Type,
    /// Effects, including reentrancy / exception / suspension (FINAL.md §2.3).
    pub effects: EffectSummary,
    /// Fact references: the proof facts attached to this function.
    pub facts: Vec<Fact>,
    /// Call-graph edges: the direct callees of this function.
    pub callees: Vec<FuncId>,
    /// Estimated native code size in bytes (BASELINE code-size gate).
    pub code_size_estimate: u64,
    /// blake3 of the packaged bytecode this summary describes.
    pub bytecode_hash: [u8; 32],
    /// The world this summary was built against (F6).
    pub world: WorldDeps,
    /// blake3 over every other field (see [`record_hash`]).
    pub summary_hash: [u8; 32],
}

impl SummaryRecord {
    /// Build a record from the plain summary plus the artifact-level extras.
    pub fn from_summary(summary: &FunctionSummary, extras: &SummaryExtras) -> Self {
        SummaryRecord {
            func_id: summary.func_id,
            name: summary.name.clone(),
            param_types: summary.param_types.clone(),
            return_type: summary.return_type.clone(),
            effects: summary.effects.clone(),
            facts: summary.facts.clone(),
            callees: extras.callees.clone(),
            code_size_estimate: extras.code_size_estimate,
            bytecode_hash: summary.bytecode_hash,
            world: extras.world.clone(),
            summary_hash: summary.summary_hash,
        }
    }

    /// The plain summary this record carries (for the existing artifact format).
    pub fn to_summary(&self) -> FunctionSummary {
        FunctionSummary {
            func_id: self.func_id,
            name: self.name.clone(),
            param_types: self.param_types.clone(),
            return_type: self.return_type.clone(),
            effects: self.effects.clone(),
            facts: self.facts.clone(),
            bytecode_hash: self.bytecode_hash,
            summary_hash: self.summary_hash,
        }
    }

    /// Set `summary_hash` to the content hash of this record.
    pub fn seal(&mut self) {
        self.summary_hash = record_hash(self);
    }

    /// Canonicalize every collection in place (sort + dedup).
    pub fn canonicalize(&mut self) {
        self.callees.sort_by_key(|c| c.0);
        self.callees.dedup();
        self.facts = sorted_facts(&self.facts);
        self.world.canonicalize();
    }
}

/// Sort facts by their canonical encoding, so the *set* of facts is what is
/// hashed and the producer's emission order is not.
pub fn sorted_facts(facts: &[Fact]) -> Vec<Fact> {
    let mut v: Vec<Fact> = facts.to_vec();
    v.sort_by_cached_key(|f| encode_fact(f));
    v.dedup();
    v
}

/// blake3 of a record over every field except `summary_hash` itself, so the
/// hash is self-consistent when stored back into the record.
pub fn record_hash(rec: &SummaryRecord) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(SUMMARY_HASH_DOMAIN);
    h.update(&encode_summary_record_with(rec, [0u8; 32]));
    *h.finalize().as_bytes()
}

/// The canonical byte encoding of a record (artifact payload).
pub fn encode_summary_record(rec: &SummaryRecord) -> Vec<u8> {
    encode_summary_record_with(rec, rec.summary_hash)
}

/// Encode with an explicit `summary_hash` override — the hash computation
/// encodes the record with the field zeroed instead of cloning it.
///
/// Every collection is canonicalized *here*, not by the caller: the encoding
/// (and therefore every hash derived from it) depends on the *set* of callees,
/// facts and host summaries, never on the order the producer happened to emit
/// them in. A producer that forgets to call [`SummaryRecord::canonicalize`]
/// still gets the same bytes.
pub fn encode_summary_record_with(rec: &SummaryRecord, summary_hash: [u8; 32]) -> Vec<u8> {
    let mut w = CanonicalWriter::new();
    w.u32(b"enc-version", SUMMARY_ENCODING_VERSION);
    w.u32(b"func-id", rec.func_id.0);
    w.str(b"name", &rec.name);
    encode_type_list(&mut w, b"param-types", &rec.param_types);
    encode_type(&mut w, b"return-type", &rec.return_type);
    encode_effects(&mut w, b"effects", &rec.effects);
    encode_fact_list(&mut w, b"facts", &sorted_facts(&rec.facts));
    let mut callees = rec.callees.clone();
    callees.sort_by_key(|c| c.0);
    callees.dedup();
    encode_id_list(&mut w, b"callees", &callees);
    w.u64(b"code-size", rec.code_size_estimate);
    w.field(b"bytecode-hash", &rec.bytecode_hash);
    let mut world = rec.world.clone();
    world.canonicalize();
    encode_world_deps(&mut w, b"world", &world);
    w.field(b"summary-hash", &summary_hash);
    w.finish()
}

/// Decode a record from its canonical bytes. Strict: no trailing bytes, no
/// unknown tags, no truncated fields.
pub fn decode_summary_record(bytes: &[u8]) -> Result<SummaryRecord, SummaryError> {
    let mut r = CanonicalReader::new(bytes);
    let version = r.u32(b"enc-version")?;
    if version != SUMMARY_ENCODING_VERSION {
        return Err(SummaryError::UnsupportedVersion(version));
    }
    let rec = SummaryRecord {
        func_id: FuncId(r.u32(b"func-id")?),
        name: r.str(b"name")?.to_string(),
        param_types: decode_type_list(&mut r, b"param-types")?,
        return_type: decode_type(&mut r, b"return-type")?,
        effects: decode_effects(&mut r, b"effects")?,
        facts: decode_fact_list(&mut r, b"facts")?,
        callees: decode_id_list(&mut r, b"callees")?,
        code_size_estimate: r.u64(b"code-size")?,
        bytecode_hash: r.hash(b"bytecode-hash")?,
        world: decode_world_deps(&mut r, b"world")?,
        summary_hash: r.hash(b"summary-hash")?,
    };
    r.finish()?;
    Ok(rec)
}

/// Verify a record's self-hash. A mismatch means the record was edited after it
/// was made (a tampered artifact) or produced by a different rule.
pub fn verify_summary_record(rec: &SummaryRecord) -> Result<(), SummaryError> {
    if rec.summary_hash != record_hash(rec) {
        return Err(SummaryError::HashMismatch);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Canonical writer / reader
// ---------------------------------------------------------------------------

/// Length-prefixed canonical writer. Every field is
/// `tag_len | tag | payload_len | payload`.
pub struct CanonicalWriter {
    buf: Vec<u8>,
}

impl CanonicalWriter {
    pub fn new() -> Self {
        CanonicalWriter { buf: Vec::new() }
    }

    pub fn field(&mut self, tag: &[u8], payload: &[u8]) {
        self.buf.extend_from_slice(&(tag.len() as u64).to_le_bytes());
        self.buf.extend_from_slice(tag);
        self.buf
            .extend_from_slice(&(payload.len() as u64).to_le_bytes());
        self.buf.extend_from_slice(payload);
    }

    pub fn u8(&mut self, tag: &[u8], v: u8) {
        self.field(tag, &[v]);
    }

    pub fn u32(&mut self, tag: &[u8], v: u32) {
        self.field(tag, &v.to_le_bytes());
    }

    pub fn u64(&mut self, tag: &[u8], v: u64) {
        self.field(tag, &v.to_le_bytes());
    }

    pub fn i64(&mut self, tag: &[u8], v: i64) {
        self.field(tag, &v.to_le_bytes());
    }

    pub fn boolean(&mut self, tag: &[u8], v: bool) {
        self.field(tag, &[u8::from(v)]);
    }

    pub fn str(&mut self, tag: &[u8], s: &str) {
        self.field(tag, s.as_bytes());
    }

    pub fn hash(&mut self, tag: &[u8], h: &[u8; 32]) {
        self.field(tag, h);
    }

    /// A list of already-encoded items: `count` then each item length-prefixed.
    pub fn encoded_list(&mut self, tag: &[u8], items: &[Vec<u8>]) {
        let mut payload = Vec::new();
        payload.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for it in items {
            payload.extend_from_slice(&(it.len() as u64).to_le_bytes());
            payload.extend_from_slice(it);
        }
        self.field(tag, &payload);
    }

    pub fn finish(self) -> Vec<u8> {
        self.buf
    }
}

impl Default for CanonicalWriter {
    fn default() -> Self {
        Self::new()
    }
}

/// Strict canonical reader. Every read advances a cursor; `finish` proves the
/// whole buffer was consumed.
pub struct CanonicalReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> CanonicalReader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        CanonicalReader { buf, pos: 0 }
    }

    /// Bytes still unread.
    pub fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], SummaryError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(SummaryError::LengthOverflow)?;
        if end > self.buf.len() {
            return Err(SummaryError::Truncated {
                at: self.pos,
                need: n,
                have: self.buf.len() - self.pos,
            });
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u64_raw(&mut self) -> Result<u64, SummaryError> {
        let b = self.take(8)?;
        let arr: [u8; 8] = b
            .try_into()
            .map_err(|_| SummaryError::Truncated { at: self.pos, need: 8, have: b.len() })?;
        Ok(u64::from_le_bytes(arr))
    }

    /// Read one tagged field and return its payload.
    pub fn field(&mut self, tag: &[u8]) -> Result<&'a [u8], SummaryError> {
        let tl = self.u64_raw()? as usize;
        let t = self.take(tl)?;
        if t != tag {
            return Err(SummaryError::TagMismatch {
                expected: String::from_utf8_lossy(tag).into_owned(),
                got: String::from_utf8_lossy(t).into_owned(),
            });
        }
        let pl = self.u64_raw()? as usize;
        self.take(pl)
    }

    /// Read a list of already-encoded items.
    pub fn encoded_list(&mut self, tag: &[u8]) -> Result<Vec<&'a [u8]>, SummaryError> {
        let payload = self.field(tag)?;
        let mut r = CanonicalReader::new(payload);
        let count = r.u64_raw()? as usize;
        let mut out = Vec::with_capacity(count.min(4096));
        for _ in 0..count {
            let n = r.u64_raw()? as usize;
            out.push(r.take(n)?);
        }
        if r.remaining() != 0 {
            return Err(SummaryError::TrailingBytes { extra: r.remaining() });
        }
        Ok(out)
    }

    pub fn u8(&mut self, tag: &[u8]) -> Result<u8, SummaryError> {
        let p = self.field(tag)?;
        p.first().copied().ok_or(SummaryError::Truncated { at: 0, need: 1, have: 0 })
    }

    pub fn u32(&mut self, tag: &[u8]) -> Result<u32, SummaryError> {
        let p = self.field(tag)?;
        let arr: [u8; 4] = p
            .try_into()
            .map_err(|_| SummaryError::Truncated { at: 0, need: 4, have: p.len() })?;
        Ok(u32::from_le_bytes(arr))
    }

    pub fn u64(&mut self, tag: &[u8]) -> Result<u64, SummaryError> {
        let p = self.field(tag)?;
        let arr: [u8; 8] = p
            .try_into()
            .map_err(|_| SummaryError::Truncated { at: 0, need: 8, have: p.len() })?;
        Ok(u64::from_le_bytes(arr))
    }

    pub fn i64(&mut self, tag: &[u8]) -> Result<i64, SummaryError> {
        Ok(self.u64(tag)? as i64)
    }

    pub fn boolean(&mut self, tag: &[u8]) -> Result<bool, SummaryError> {
        Ok(self.u8(tag)? != 0)
    }

    pub fn str(&mut self, tag: &[u8]) -> Result<&'a str, SummaryError> {
        let p = self.field(tag)?;
        std::str::from_utf8(p).map_err(|_| SummaryError::BadUtf8)
    }

    pub fn hash(&mut self, tag: &[u8]) -> Result<[u8; 32], SummaryError> {
        let p = self.field(tag)?;
        let arr: [u8; 32] = p
            .try_into()
            .map_err(|_| SummaryError::Truncated { at: 0, need: 32, have: p.len() })?;
        Ok(arr)
    }

    /// Prove the whole buffer was consumed.
    pub fn finish(&self) -> Result<(), SummaryError> {
        if self.pos == self.buf.len() {
            Ok(())
        } else {
            Err(SummaryError::TrailingBytes {
                extra: self.buf.len() - self.pos,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Type
// ---------------------------------------------------------------------------

fn encode_type(w: &mut CanonicalWriter, tag: &[u8], t: &Type) {
    let mut p = CanonicalWriter::new();
    match t {
        Type::Bot => p.u8(b"k", 0),
        Type::I32 { range } => {
            p.u8(b"k", 1);
            encode_opt_i32_range(&mut p, b"r", *range);
        }
        Type::U32 { range } => {
            p.u8(b"k", 2);
            encode_opt_u32_range(&mut p, b"r", *range);
        }
        Type::I64 { range } => {
            p.u8(b"k", 3);
            encode_opt_i64_range(&mut p, b"r", *range);
        }
        Type::F64 => p.u8(b"k", 4),
        Type::OrderedF64 => p.u8(b"k", 5),
        Type::NonNaNNonNegZeroF64 => p.u8(b"k", 6),
        Type::Bool => p.u8(b"k", 7),
        Type::Null => p.u8(b"k", 8),
        Type::Undefined => p.u8(b"k", 9),
        Type::JxValue => p.u8(b"k", 10),
        Type::ShapeObject(s) => {
            p.u8(b"k", 11);
            p.u64(b"s", u64::from(*s));
        }
        Type::ShapeUnion(v) => {
            p.u8(b"k", 12);
            p.encoded_list(b"v", &v.iter().map(|s| u64_vec(u64::from(*s))).collect::<Vec<_>>());
        }
        Type::GenericObject => p.u8(b"k", 13),
        Type::ArrayObject(k) => {
            p.u8(b"k", 14);
            p.u8(b"e", elem_kind_tag(*k));
        }
        Type::MapObject(k, v) => {
            p.u8(b"k", 15);
            encode_type(&mut p, b"k", k);
            encode_type(&mut p, b"v", v);
        }
        Type::SetObject(k) => {
            p.u8(b"k", 16);
            encode_type(&mut p, b"k", k);
        }
        Type::WeakMapObject => p.u8(b"k", 17),
        Type::Latin1String => p.u8(b"k", 18),
        Type::UTF16String => p.u8(b"k", 19),
        Type::RopeString(v) => {
            p.u8(b"k", 20);
            encode_type_list(&mut p, b"t", v);
        }
        Type::ClosureObject(v) => {
            p.u8(b"k", 21);
            p.encoded_list(b"t", &v.iter().map(|s| u64_vec(*s as u64)).collect::<Vec<_>>());
        }
        Type::FunctionObject(tg) => {
            p.u8(b"k", 22);
            encode_function_target(&mut p, b"t", tg);
        }
        Type::ProxyObject(h, t) => {
            p.u8(b"k", 23);
            encode_type(&mut p, b"h", h);
            encode_type(&mut p, b"t", t);
        }
        Type::DynamicObject => p.u8(b"k", 24),
        Type::DynamicFunction(t) => {
            p.u8(b"k", 25);
            encode_type(&mut p, b"t", t);
        }
        Type::WithScope(a, b) => {
            p.u8(b"k", 26);
            encode_type(&mut p, b"a", a);
            encode_type(&mut p, b"b", b);
        }
        Type::Top => p.u8(b"k", 27),
    }
    w.field(tag, &p.finish());
}

fn decode_type(r: &mut CanonicalReader<'_>, tag: &[u8]) -> Result<Type, SummaryError> {
    let p = r.field(tag)?;
    let mut q = CanonicalReader::new(p);
    let k = q.u8(b"k")?;
    let t = match k {
        0 => Type::Bot,
        1 => Type::I32 { range: decode_opt_i32_range(&mut q, b"r")? },
        2 => Type::U32 { range: decode_opt_u32_range(&mut q, b"r")? },
        3 => Type::I64 { range: decode_opt_i64_range(&mut q, b"r")? },
        4 => Type::F64,
        5 => Type::OrderedF64,
        6 => Type::NonNaNNonNegZeroF64,
        7 => Type::Bool,
        8 => Type::Null,
        9 => Type::Undefined,
        10 => Type::JxValue,
        11 => Type::ShapeObject(q.u64(b"s")? as u16),
        12 => Type::ShapeUnion(
            q.encoded_list(b"v")?
                .into_iter()
                .map(|b| u64_from_bytes(b).map(|v| v as u16))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        13 => Type::GenericObject,
        14 => Type::ArrayObject(elem_kind_from_tag(q.u8(b"e")?)),
        15 => Type::MapObject(
            Box::new(decode_type(&mut q, b"k")?),
            Box::new(decode_type(&mut q, b"v")?),
        ),
        16 => Type::SetObject(Box::new(decode_type(&mut q, b"k")?)),
        17 => Type::WeakMapObject,
        18 => Type::Latin1String,
        19 => Type::UTF16String,
        20 => Type::RopeString(decode_type_list(&mut q, b"t")?),
        21 => Type::ClosureObject(
            q.encoded_list(b"t")?
                .into_iter()
                .map(|b| u64_from_bytes(b).map(|v| v as usize))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        22 => Type::FunctionObject(decode_function_target(&mut q, b"t")?),
        23 => Type::ProxyObject(
            Box::new(decode_type(&mut q, b"h")?),
            Box::new(decode_type(&mut q, b"t")?),
        ),
        24 => Type::DynamicObject,
        25 => Type::DynamicFunction(Box::new(decode_type(&mut q, b"t")?)),
        26 => Type::WithScope(
            Box::new(decode_type(&mut q, b"a")?),
            Box::new(decode_type(&mut q, b"b")?),
        ),
        27 => Type::Top,
        other => return Err(SummaryError::UnknownVariant(format!("Type kind {}", other))),
    };
    q.finish()?;
    Ok(t)
}

fn encode_type_list(w: &mut CanonicalWriter, tag: &[u8], ts: &[Type]) {
    let items: Vec<Vec<u8>> = ts
        .iter()
        .map(|t| {
            let mut p = CanonicalWriter::new();
            encode_type(&mut p, b"t", t);
            p.finish()
        })
        .collect();
    w.encoded_list(tag, &items);
}

fn decode_type_list(r: &mut CanonicalReader<'_>, tag: &[u8]) -> Result<Vec<Type>, SummaryError> {
    let items = r.encoded_list(tag)?;
    let mut out = Vec::with_capacity(items.len());
    for it in items {
        let mut q = CanonicalReader::new(it);
        out.push(decode_type(&mut q, b"t")?);
        q.finish()?;
    }
    Ok(out)
}

fn encode_function_target(w: &mut CanonicalWriter, tag: &[u8], t: &FunctionTarget) {
    let mut p = CanonicalWriter::new();
    match t {
        FunctionTarget::Known(u) => {
            p.u8(b"k", 0);
            p.u64(b"u", *u as u64);
        }
        FunctionTarget::Multi(v) => {
            p.u8(b"k", 1);
            p.encoded_list(b"u", &v.iter().map(|s| u64_vec(*s as u64)).collect::<Vec<_>>());
        }
        FunctionTarget::Unknown => p.u8(b"k", 2),
    }
    w.field(tag, &p.finish());
}

fn decode_function_target(
    r: &mut CanonicalReader<'_>,
    tag: &[u8],
) -> Result<FunctionTarget, SummaryError> {
    let p = r.field(tag)?;
    let mut q = CanonicalReader::new(p);
    let out = match q.u8(b"k")? {
        0 => FunctionTarget::Known(q.u64(b"u")? as usize),
        1 => FunctionTarget::Multi(
            q.encoded_list(b"u")?
                .into_iter()
                .map(|b| u64_from_bytes(b).map(|v| v as usize))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        2 => FunctionTarget::Unknown,
        other => {
            return Err(SummaryError::UnknownVariant(format!(
                "FunctionTarget kind {}",
                other
            )))
        }
    };
    q.finish()?;
    Ok(out)
}

fn elem_kind_tag(k: ElemKind) -> u8 {
    k as u8
}

fn elem_kind_from_tag(t: u8) -> ElemKind {
    match t {
        0 => ElemKind::PackedSmi,
        1 => ElemKind::PackedFloat64,
        2 => ElemKind::PackedDouble,
        3 => ElemKind::PackedObject,
        4 => ElemKind::HoleySmi,
        5 => ElemKind::HoleyFloat64,
        6 => ElemKind::HoleyDouble,
        7 => ElemKind::HoleyObject,
        _ => ElemKind::Dictionary,
    }
}

fn u64_vec(v: u64) -> Vec<u8> {
    v.to_le_bytes().to_vec()
}

fn u64_from_bytes(b: &[u8]) -> Result<u64, SummaryError> {
    let arr: [u8; 8] = b
        .try_into()
        .map_err(|_| SummaryError::Truncated { at: 0, need: 8, have: b.len() })?;
    Ok(u64::from_le_bytes(arr))
}

fn encode_opt_i32_range(w: &mut CanonicalWriter, tag: &[u8], r: Option<(i32, i32)>) {
    match r {
        None => {
            let mut absent = CanonicalWriter::new();
            absent.boolean(b"present", false);
            w.field(tag, &absent.finish());
        }
        Some((lo, hi)) => {
            let mut p = CanonicalWriter::new();
            p.boolean(b"present", true);
            p.i64(b"lo", i64::from(lo));
            p.i64(b"hi", i64::from(hi));
            w.field(tag, &p.finish());
        }
    }
}

fn decode_opt_i32_range(
    r: &mut CanonicalReader<'_>,
    tag: &[u8],
) -> Result<Option<(i32, i32)>, SummaryError> {
    let p = r.field(tag)?;
    let mut q = CanonicalReader::new(p);
    if !q.boolean(b"present")? {
        q.finish()?;
        return Ok(None);
    }
    let lo = q.i64(b"lo")?;
    let hi = q.i64(b"hi")?;
    q.finish()?;
    // A range that does not fit the declared width is a malformed record, not a
    // silently narrowed one.
    let narrow = |v: i64| -> Result<i32, SummaryError> {
        i32::try_from(v).map_err(|_| SummaryError::UnknownVariant(format!("i32 range {}", v)))
    };
    Ok(Some((narrow(lo)?, narrow(hi)?)))
}

fn encode_opt_u32_range(w: &mut CanonicalWriter, tag: &[u8], r: Option<(u32, u32)>) {
    match r {
        None => {
            let mut absent = CanonicalWriter::new();
            absent.boolean(b"present", false);
            w.field(tag, &absent.finish());
        }
        Some((lo, hi)) => {
            let mut p = CanonicalWriter::new();
            p.boolean(b"present", true);
            p.u64(b"lo", u64::from(lo));
            p.u64(b"hi", u64::from(hi));
            w.field(tag, &p.finish());
        }
    }
}

fn decode_opt_u32_range(
    r: &mut CanonicalReader<'_>,
    tag: &[u8],
) -> Result<Option<(u32, u32)>, SummaryError> {
    let p = r.field(tag)?;
    let mut q = CanonicalReader::new(p);
    if !q.boolean(b"present")? {
        q.finish()?;
        return Ok(None);
    }
    let lo = q.u64(b"lo")?;
    let hi = q.u64(b"hi")?;
    q.finish()?;
    let narrow = |v: u64| -> Result<u32, SummaryError> {
        u32::try_from(v).map_err(|_| SummaryError::UnknownVariant(format!("u32 range {}", v)))
    };
    Ok(Some((narrow(lo)?, narrow(hi)?)))
}

fn encode_opt_i64_range(w: &mut CanonicalWriter, tag: &[u8], r: Option<(i64, i64)>) {
    match r {
        None => {
            let mut absent = CanonicalWriter::new();
            absent.boolean(b"present", false);
            w.field(tag, &absent.finish());
        }
        Some((lo, hi)) => {
            let mut p = CanonicalWriter::new();
            p.boolean(b"present", true);
            p.i64(b"lo", lo);
            p.i64(b"hi", hi);
            w.field(tag, &p.finish());
        }
    }
}

fn decode_opt_i64_range(
    r: &mut CanonicalReader<'_>,
    tag: &[u8],
) -> Result<Option<(i64, i64)>, SummaryError> {
    let p = r.field(tag)?;
    let mut q = CanonicalReader::new(p);
    if !q.boolean(b"present")? {
        q.finish()?;
        return Ok(None);
    }
    let lo = q.i64(b"lo")?;
    let hi = q.i64(b"hi")?;
    q.finish()?;
    Ok(Some((lo, hi)))
}

fn encode_opt_u64_range(w: &mut CanonicalWriter, tag: &[u8], r: Option<(u64, u64)>) {
    match r {
        None => {
            let mut absent = CanonicalWriter::new();
            absent.boolean(b"present", false);
            w.field(tag, &absent.finish());
        }
        Some((lo, hi)) => {
            let mut p = CanonicalWriter::new();
            p.boolean(b"present", true);
            p.u64(b"lo", lo);
            p.u64(b"hi", hi);
            w.field(tag, &p.finish());
        }
    }
}

fn decode_opt_u64_range(
    r: &mut CanonicalReader<'_>,
    tag: &[u8],
) -> Result<Option<(u64, u64)>, SummaryError> {
    let p = r.field(tag)?;
    let mut q = CanonicalReader::new(p);
    if !q.boolean(b"present")? {
        q.finish()?;
        return Ok(None);
    }
    let lo = q.u64(b"lo")?;
    let hi = q.u64(b"hi")?;
    q.finish()?;
    Ok(Some((lo, hi)))
}

// ---------------------------------------------------------------------------
// Effects
// ---------------------------------------------------------------------------

fn encode_location(w: &mut CanonicalWriter, tag: &[u8], l: &Location) {
    let mut p = CanonicalWriter::new();
    match l {
        Location::Scalar(v) => {
            p.u8(b"k", 0);
            p.u32(b"v", v.0);
        }
        Location::Field(v, off) => {
            p.u8(b"k", 1);
            p.u32(b"v", v.0);
            p.u32(b"o", *off);
        }
        Location::AllFields(v) => {
            p.u8(b"k", 2);
            p.u32(b"v", v.0);
        }
        Location::Elements(v) => {
            p.u8(b"k", 3);
            p.u32(b"v", v.0);
        }
        Location::AnyElements => p.u8(b"k", 4),
        Location::Globals => p.u8(b"k", 5),
        Location::BumpState => p.u8(b"k", 6),
        Location::Top => p.u8(b"k", 7),
    }
    w.field(tag, &p.finish());
}

fn decode_location(r: &mut CanonicalReader<'_>, tag: &[u8]) -> Result<Location, SummaryError> {
    let p = r.field(tag)?;
    let mut q = CanonicalReader::new(p);
    let out = match q.u8(b"k")? {
        0 => Location::Scalar(ValueId(q.u32(b"v")?)),
        1 => Location::Field(ValueId(q.u32(b"v")?), q.u32(b"o")?),
        2 => Location::AllFields(ValueId(q.u32(b"v")?)),
        3 => Location::Elements(ValueId(q.u32(b"v")?)),
        4 => Location::AnyElements,
        5 => Location::Globals,
        6 => Location::BumpState,
        7 => Location::Top,
        other => return Err(SummaryError::UnknownVariant(format!("Location kind {}", other))),
    };
    q.finish()?;
    Ok(out)
}

fn encode_location_set(w: &mut CanonicalWriter, tag: &[u8], s: &LocationSet) {
    let mut p = CanonicalWriter::new();
    p.boolean(b"top", s.is_top());
    let locs: Vec<Vec<u8>> = s
        .iter()
        .map(|l| {
            let mut q = CanonicalWriter::new();
            encode_location(&mut q, b"l", l);
            q.finish()
        })
        .collect();
    p.encoded_list(b"locs", &locs);
    w.field(tag, &p.finish());
}

fn decode_location_set(
    r: &mut CanonicalReader<'_>,
    tag: &[u8],
) -> Result<LocationSet, SummaryError> {
    let p = r.field(tag)?;
    let mut q = CanonicalReader::new(p);
    let top = q.boolean(b"top")?;
    let items = q.encoded_list(b"locs")?;
    let mut out = LocationSet::new();
    if top {
        out = LocationSet::top();
    }
    for it in items {
        let mut i = CanonicalReader::new(it);
        let l = decode_location(&mut i, b"l")?;
        i.finish()?;
        out.insert(l);
    }
    q.finish()?;
    Ok(out)
}

fn encode_effects(w: &mut CanonicalWriter, tag: &[u8], e: &EffectSummary) {
    let mut p = CanonicalWriter::new();
    encode_location_set(&mut p, b"reads", &e.reads);
    encode_location_set(&mut p, b"writes", &e.writes);
    p.boolean(b"user-code", e.may_call_user_code);
    p.boolean(b"host", e.may_call_host);
    p.boolean(b"reenter", e.may_reenter);
    p.boolean(b"throw", e.may_throw);
    p.boolean(b"alloc", e.may_allocate);
    p.boolean(b"safepoint", e.may_safepoint);
    p.boolean(b"suspend", e.may_suspend);
    p.boolean(b"shared", e.may_access_shared_memory);
    match e.atomic_ordering {
        None => {
            let mut absent = CanonicalWriter::new();
            absent.boolean(b"present", false);
            p.field(b"atomic", &absent.finish());
        }
        Some(o) => {
            let mut a = CanonicalWriter::new();
            a.boolean(b"present", true);
            a.u8(b"o", atomic_tag(o));
            p.field(b"atomic", &a.finish());
        }
    }
    // DORADD Phase 1a: the explicit R/W footprint. Encoded last so the
    // field order of the pre-Phase-1a payload is unchanged, and covered by
    // `record_hash` like every other field.
    encode_footprint(&mut p, b"footprint", &e.footprint);
    w.field(tag, &p.finish());
}

fn decode_effects(r: &mut CanonicalReader<'_>, tag: &[u8]) -> Result<EffectSummary, SummaryError> {
    let p = r.field(tag)?;
    let mut q = CanonicalReader::new(p);
    let out = EffectSummary {
        reads: decode_location_set(&mut q, b"reads")?,
        writes: decode_location_set(&mut q, b"writes")?,
        may_call_user_code: q.boolean(b"user-code")?,
        may_call_host: q.boolean(b"host")?,
        may_reenter: q.boolean(b"reenter")?,
        may_throw: q.boolean(b"throw")?,
        may_allocate: q.boolean(b"alloc")?,
        may_safepoint: q.boolean(b"safepoint")?,
        may_suspend: q.boolean(b"suspend")?,
        may_access_shared_memory: q.boolean(b"shared")?,
        atomic_ordering: {
            let a = q.field(b"atomic")?;
            let mut ar = CanonicalReader::new(a);
            if !ar.boolean(b"present")? {
                ar.finish()?;
                None
            } else {
                let o = atomic_from_tag(ar.u8(b"o")?);
                ar.finish()?;
                Some(o)
            }
        },
        footprint: decode_footprint(&mut q, b"footprint")?,
    };
    q.finish()?;
    Ok(out)
}

fn atomic_tag(o: AtomicOrdering) -> u8 {
    match o {
        AtomicOrdering::Relaxed => 0,
        AtomicOrdering::Acquire => 1,
        AtomicOrdering::Release => 2,
        AtomicOrdering::AcqRel => 3,
        AtomicOrdering::SeqCst => 4,
    }
}

fn atomic_from_tag(t: u8) -> AtomicOrdering {
    match t {
        0 => AtomicOrdering::Relaxed,
        1 => AtomicOrdering::Acquire,
        2 => AtomicOrdering::Release,
        3 => AtomicOrdering::AcqRel,
        _ => AtomicOrdering::SeqCst,
    }
}

// ---------------------------------------------------------------------------
// Facts
// ---------------------------------------------------------------------------

fn encode_property_key(w: &mut CanonicalWriter, tag: &[u8], k: &PropertyKey) {
    let mut p = CanonicalWriter::new();
    match k {
        PropertyKey::Static(n) => {
            p.u8(b"k", 0);
            p.u32(b"n", *n);
        }
        PropertyKey::Dynamic => p.u8(b"k", 1),
    }
    w.field(tag, &p.finish());
}

fn decode_property_key(
    r: &mut CanonicalReader<'_>,
    tag: &[u8],
) -> Result<PropertyKey, SummaryError> {
    let p = r.field(tag)?;
    let mut q = CanonicalReader::new(p);
    let out = match q.u8(b"k")? {
        0 => PropertyKey::Static(q.u32(b"n")?),
        1 => PropertyKey::Dynamic,
        other => {
            return Err(SummaryError::UnknownVariant(format!(
                "PropertyKey kind {}",
                other
            )))
        }
    };
    q.finish()?;
    Ok(out)
}

/// Canonical encoding of one fact (also its sort key).
pub fn encode_fact(f: &Fact) -> Vec<u8> {
    let mut p = CanonicalWriter::new();
    match f {
        Fact::NonNull(v) => {
            p.u8(b"k", 0);
            p.u32(b"v", v.0);
        }
        Fact::ValueType(v, t) => {
            p.u8(b"k", 1);
            p.u32(b"v", v.0);
            encode_type(&mut p, b"t", t);
        }
        Fact::ExactInteger(v) => {
            p.u8(b"k", 2);
            p.u32(b"v", v.0);
        }
        Fact::IntRange(v, lo, hi) => {
            p.u8(b"k", 3);
            p.u32(b"v", v.0);
            p.i64(b"lo", *lo);
            p.i64(b"hi", *hi);
        }
        Fact::ShapeFact(v, s) => {
            p.u8(b"k", 4);
            p.u32(b"v", v.0);
            p.u64(b"s", u64::from(s.0));
        }
        Fact::OwnDataProperty(v, k) => {
            p.u8(b"k", 5);
            p.u32(b"v", v.0);
            encode_property_key(&mut p, b"p", k);
        }
        Fact::PrototypeFact(v, chain) => {
            p.u8(b"k", 6);
            p.u32(b"v", v.0);
            p.encoded_list(b"c", &chain.iter().map(|s| u64_vec(u64::from(s.0))).collect::<Vec<_>>());
        }
        Fact::InBounds(v, lo, hi) => {
            p.u8(b"k", 7);
            p.u32(b"v", v.0);
            p.u64(b"lo", *lo);
            p.u64(b"hi", *hi);
        }
        Fact::StableBacking(v) => {
            p.u8(b"k", 8);
            p.u32(b"v", v.0);
        }
        Fact::NoAlias(a, b) => {
            p.u8(b"k", 9);
            p.u32(b"a", a.0);
            p.u32(b"b", b.0);
        }
        Fact::NoEscape(v) => {
            p.u8(b"k", 10);
            p.u32(b"v", v.0);
        }
        Fact::NoCapture(v) => {
            p.u8(b"k", 11);
            p.u32(b"v", v.0);
        }
        Fact::IdentityPreserved(v) => {
            p.u8(b"k", 12);
            p.u32(b"v", v.0);
        }
        Fact::MemoryDependenceFree(i) => {
            p.u8(b"k", 13);
            p.u32(b"i", i.0);
        }
        Fact::CallTarget(v, f) => {
            p.u8(b"k", 14);
            p.u32(b"v", v.0);
            p.u32(b"f", f.0);
        }
        Fact::Aligned(v, a) => {
            p.u8(b"k", 15);
            p.u32(b"v", v.0);
            p.u32(b"a", *a);
        }
        Fact::FPReassoc(i) => {
            p.u8(b"k", 16);
            p.u32(b"i", i.0);
        }
    }
    p.finish()
}

fn decode_fact(mut r: &mut CanonicalReader<'_>) -> Result<Fact, SummaryError> {
    let out = match r.u8(b"k")? {
        0 => Fact::NonNull(ValueId(r.u32(b"v")?)),
        1 => Fact::ValueType(ValueId(r.u32(b"v")?), decode_type(&mut r, b"t")?),
        2 => Fact::ExactInteger(ValueId(r.u32(b"v")?)),
        3 => Fact::IntRange(ValueId(r.u32(b"v")?), r.i64(b"lo")?, r.i64(b"hi")?),
        4 => Fact::ShapeFact(ValueId(r.u32(b"v")?), ShapeId(r.u64(b"s")? as u16)),
        5 => Fact::OwnDataProperty(ValueId(r.u32(b"v")?), decode_property_key(&mut r, b"p")?),
        6 => Fact::PrototypeFact(
            ValueId(r.u32(b"v")?),
            r.encoded_list(b"c")?
                .into_iter()
                .map(|b| u64_from_bytes(b).map(|v| ShapeId(v as u16)))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        7 => Fact::InBounds(ValueId(r.u32(b"v")?), r.u64(b"lo")?, r.u64(b"hi")?),
        8 => Fact::StableBacking(ValueId(r.u32(b"v")?)),
        9 => Fact::NoAlias(ValueId(r.u32(b"a")?), ValueId(r.u32(b"b")?)),
        10 => Fact::NoEscape(ValueId(r.u32(b"v")?)),
        11 => Fact::NoCapture(ValueId(r.u32(b"v")?)),
        12 => Fact::IdentityPreserved(ValueId(r.u32(b"v")?)),
        13 => Fact::MemoryDependenceFree(InstId(r.u32(b"i")?)),
        14 => Fact::CallTarget(ValueId(r.u32(b"v")?), FuncId(r.u32(b"f")?)),
        15 => Fact::Aligned(ValueId(r.u32(b"v")?), r.u32(b"a")?),
        16 => Fact::FPReassoc(InstId(r.u32(b"i")?)),
        other => return Err(SummaryError::UnknownVariant(format!("Fact kind {}", other))),
    };
    r.finish()?;
    Ok(out)
}

fn encode_fact_list(w: &mut CanonicalWriter, tag: &[u8], facts: &[Fact]) {
    let items: Vec<Vec<u8>> = facts.iter().map(encode_fact).collect();
    w.encoded_list(tag, &items);
}

fn decode_fact_list(r: &mut CanonicalReader<'_>, tag: &[u8]) -> Result<Vec<Fact>, SummaryError> {
    let items = r.encoded_list(tag)?;
    let mut out = Vec::with_capacity(items.len());
    for it in items {
        let mut q = CanonicalReader::new(it);
        out.push(decode_fact(&mut q)?);
        q.finish()?;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Ids
// ---------------------------------------------------------------------------

fn encode_id_list(w: &mut CanonicalWriter, tag: &[u8], ids: &[FuncId]) {
    let items: Vec<Vec<u8>> = ids.iter().map(|f| u64_vec(u64::from(f.0))).collect();
    w.encoded_list(tag, &items);
}

fn decode_id_list(r: &mut CanonicalReader<'_>, tag: &[u8]) -> Result<Vec<FuncId>, SummaryError> {
    let items = r.encoded_list(tag)?;
    let mut out = Vec::with_capacity(items.len());
    for it in items {
        out.push(FuncId(u64_from_bytes(it)? as u32));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// World deps (defined in `world_match`, encoded here so the record is one blob)
// ---------------------------------------------------------------------------

fn encode_world_deps(w: &mut CanonicalWriter, tag: &[u8], d: &WorldDeps) {
    let mut p = CanonicalWriter::new();
    p.u32(b"runtime-abi", d.runtime_abi_version);
    p.u32(b"gc-stackmap-abi", d.gc_stackmap_abi_version);
    p.u8(b"fp", d.fp_profile.tag());
    let items: Vec<Vec<u8>> = d
        .host_summaries
        .iter()
        .map(|h| {
            let mut q = CanonicalWriter::new();
            q.str(b"symbol", &h.symbol);
            q.hash(b"hash", &h.summary_hash);
            q.finish()
        })
        .collect();
    p.encoded_list(b"host", &items);
    w.field(tag, &p.finish());
}

fn decode_world_deps(r: &mut CanonicalReader<'_>, tag: &[u8]) -> Result<WorldDeps, SummaryError> {
    let p = r.field(tag)?;
    let mut q = CanonicalReader::new(p);
    let mut out = WorldDeps {
        runtime_abi_version: q.u32(b"runtime-abi")?,
        gc_stackmap_abi_version: q.u32(b"gc-stackmap-abi")?,
        fp_profile: super::world_match::fp_profile_from_tag(q.u8(b"fp")?),
        host_summaries: Vec::new(),
    };
    for it in q.encoded_list(b"host")? {
        let mut h = CanonicalReader::new(it);
        let symbol = h.str(b"symbol")?.to_string();
        let summary_hash = h.hash(b"hash")?;
        h.finish()?;
        out.host_summaries.push(super::world_match::HostSummaryRef {
            symbol,
            summary_hash,
        });
    }
    q.finish()?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// DORADD Phase 1 — the canonical footprint section
//
// The summary record's own field layout is unchanged (so a version-1
// artifact stays loadable); the explicit R/W footprints travel as their
// own versioned, hashed section that the loader pairs with the record by
// function id. The section is the artifact payload of the DORADD Phase-1
// experiment: the per-instruction region sets the independent verifier
// (`verify::doradd0`) re-derives before any disjointness admission may
// lean on them.
//
// Three rules make it canonical, the same ones the record follows:
// length-prefixed tagged fields, no unordered collection ever reaches the
// bytes (`BTreeMap`/`BTreeSet` throughout), and fixed-width integers.
// The decoder is strict: a wrong section version, a truncated field, a
// trailing byte, an unknown region kind, a `complete` footprint carrying
// `Top`, an unknown footprint carrying regions, or an inverted interval
// endpoint are all decode errors — never a partially-trusted section.
// ---------------------------------------------------------------------------

/// Version of the canonical footprint-section encoding. Bumped whenever a
/// field is added, removed or re-tagged: a section written by version *n*
/// is never decoded as version *n+1*.
pub const FOOTPRINT_ENCODING_VERSION: u32 = 1;

/// Domain separator of the section content hash. Changing it changes
/// every section hash, which is the point.
pub const FOOTPRINT_HASH_DOMAIN: &[u8] = b"jx-footprint-record-v1";

/// The decoded footprint section: the table plus its self-hash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FootprintSection {
    /// The function this section describes (the loader pairs it with the
    /// summary record of the same id).
    pub func_id: FuncId,
    /// The per-instruction footprints.
    pub table: FootprintTable,
    /// blake3 over the encoded table (see [`footprint_section_hash`]).
    pub hash: [u8; 32],
}

/// blake3 of a table over its canonical encoding with the hash field
/// zeroed, so the hash is self-consistent when stored back.
pub fn footprint_section_hash(table: &FootprintTable) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(FOOTPRINT_HASH_DOMAIN);
    h.update(&encode_footprint_section_with(FuncId(0), table, [0u8; 32]));
    *h.finalize().as_bytes()
}

/// The canonical byte encoding of a footprint section (artifact payload).
pub fn encode_footprint_section(func_id: FuncId, table: &FootprintTable) -> Vec<u8> {
    encode_footprint_section_with(func_id, table, footprint_section_hash(table))
}

/// Encode with an explicit hash override (the hash computation encodes
/// with the field zeroed instead of cloning the table).
pub fn encode_footprint_section_with(
    func_id: FuncId,
    table: &FootprintTable,
    hash: [u8; 32],
) -> Vec<u8> {
    let mut w = CanonicalWriter::new();
    w.u32(b"enc-version", FOOTPRINT_ENCODING_VERSION);
    w.u32(b"func-id", func_id.0);
    let entries: Vec<Vec<u8>> = table
        .iter()
        .map(|(inst, fp)| {
            let mut e = CanonicalWriter::new();
            e.u32(b"inst", inst.0);
            encode_footprint(&mut e, b"fp", fp);
            e.finish()
        })
        .collect();
    w.encoded_list(b"entries", &entries);
    w.field(b"section-hash", &hash);
    w.finish()
}

/// Decode a footprint section from its canonical bytes. Strict.
pub fn decode_footprint_section(bytes: &[u8]) -> Result<FootprintSection, SummaryError> {
    let mut r = CanonicalReader::new(bytes);
    let version = r.u32(b"enc-version")?;
    if version != FOOTPRINT_ENCODING_VERSION {
        return Err(SummaryError::UnsupportedVersion(version));
    }
    let func_id = FuncId(r.u32(b"func-id")?);
    let items = r.encoded_list(b"entries")?;
    let mut table = FootprintTable::new();
    for it in items {
        let mut e = CanonicalReader::new(it);
        let inst = InstId(e.u32(b"inst")?);
        let fp = decode_footprint(&mut e, b"fp")?;
        e.finish()?;
        table.insert(inst, fp);
    }
    let hash = r.hash(b"section-hash")?;
    r.finish()?;
    Ok(FootprintSection { func_id, table, hash })
}

/// Verify a section's self-hash. A mismatch means the section was edited
/// after it was made (a tampered artifact) or produced by a different
/// rule.
pub fn verify_footprint_section(section: &FootprintSection) -> Result<(), SummaryError> {
    if section.hash != footprint_section_hash(&section.table) {
        return Err(SummaryError::HashMismatch);
    }
    Ok(())
}

/// The loader-side pairing rule: a footprint section may accompany a
/// summary record only when it decodes, its hash verifies, and it
/// describes the same function. A version-`FOOTPRINT_ENCODING_VERSION`
/// section paired with any other record is refused whole.
pub fn pair_footprint_section(
    rec: &SummaryRecord,
    section: &FootprintSection,
) -> Result<(), SummaryError> {
    if section.func_id != rec.func_id {
        return Err(SummaryError::Decode(format!(
            "footprint section is for function {:?}, record is {:?}",
            section.func_id, rec.func_id
        )));
    }
    verify_footprint_section(section)
}

fn encode_footprint(w: &mut CanonicalWriter, tag: &[u8], fp: &Footprint) {
    let mut p = CanonicalWriter::new();
    p.boolean(b"complete", fp.complete);
    p.u64(b"epoch", fp.epoch);
    let reads: Vec<Vec<u8>> = fp
        .reads
        .iter()
        .map(|r| {
            let mut q = CanonicalWriter::new();
            encode_footprint_region(&mut q, b"r", r);
            q.finish()
        })
        .collect();
    p.encoded_list(b"reads", &reads);
    let writes: Vec<Vec<u8>> = fp
        .writes
        .iter()
        .map(|r| {
            let mut q = CanonicalWriter::new();
            encode_footprint_region(&mut q, b"w", r);
            q.finish()
        })
        .collect();
    p.encoded_list(b"writes", &writes);
    w.field(tag, &p.finish());
}

fn decode_footprint(r: &mut CanonicalReader<'_>, tag: &[u8]) -> Result<Footprint, SummaryError> {
    let p = r.field(tag)?;
    let mut q = CanonicalReader::new(p);
    let complete = q.boolean(b"complete")?;
    let epoch = q.u64(b"epoch")?;
    let read_items = q.encoded_list(b"reads")?;
    let write_items = q.encoded_list(b"writes")?;
    let mut reads = BTreeSet::new();
    for it in read_items {
        let mut i = CanonicalReader::new(it);
        let region = decode_footprint_region(&mut i, b"r")?;
        i.finish()?;
        reads.insert(region);
    }
    let mut writes = BTreeSet::new();
    for it in write_items {
        let mut i = CanonicalReader::new(it);
        let region = decode_footprint_region(&mut i, b"w")?;
        i.finish()?;
        writes.insert(region);
    }
    q.finish()?;
    // Fail-closed structural checks.
    if !complete && (!reads.is_empty() || !writes.is_empty()) {
        return Err(SummaryError::Decode(
            "unknown footprint carries regions".to_string(),
        ));
    }
    for region in reads.iter().chain(writes.iter()) {
        match region {
            FootprintRegion::Top => {
                if complete {
                    return Err(SummaryError::Decode(
                        "complete footprint contains Top".to_string(),
                    ));
                }
            }
            FootprintRegion::Lease(i) if i.start > i.end => {
                return Err(SummaryError::Decode(format!(
                    "inverted lease interval: {} > {}",
                    i.start, i.end
                )));
            }
            FootprintRegion::Elems { lo, hi, .. } if lo > hi => {
                return Err(SummaryError::Decode(format!(
                    "inverted element interval: {} > {}",
                    lo, hi
                )));
            }
            _ => {}
        }
    }
    Ok(Footprint {
        reads,
        writes,
        epoch,
        complete,
    })
}

fn encode_footprint_region(w: &mut CanonicalWriter, tag: &[u8], r: &FootprintRegion) {
    let mut p = CanonicalWriter::new();
    match r {
        FootprintRegion::Lease(i) => {
            p.u8(b"k", 0);
            p.u32(b"base", i.base.0);
            p.u64(b"start", i.start);
            p.u64(b"end", i.end);
        }
        FootprintRegion::Elems { base, lo, hi } => {
            p.u8(b"k", 1);
            p.u32(b"base", base.0);
            p.u64(b"lo", *lo);
            p.u64(b"hi", *hi);
        }
        FootprintRegion::LeaseMeta { base } => {
            p.u8(b"k", 2);
            p.u32(b"base", base.0);
        }
        FootprintRegion::Field { base, offset } => {
            p.u8(b"k", 3);
            p.u32(b"base", base.0);
            p.u32(b"off", *offset);
        }
        FootprintRegion::Prop { base, key } => {
            p.u8(b"k", 4);
            p.u32(b"base", base.0);
            p.u32(b"key", *key);
        }
        FootprintRegion::PropsAll { base } => {
            p.u8(b"k", 5);
            p.u32(b"base", base.0);
        }
        FootprintRegion::Top => p.u8(b"k", 6),
    }
    w.field(tag, &p.finish());
}

fn decode_footprint_region(
    r: &mut CanonicalReader<'_>,
    tag: &[u8],
) -> Result<FootprintRegion, SummaryError> {
    let p = r.field(tag)?;
    let mut q = CanonicalReader::new(p);
    let out = match q.u8(b"k")? {
        0 => FootprintRegion::Lease(LeaseInterval {
            base: ValueId(q.u32(b"base")?),
            start: q.u64(b"start")?,
            end: q.u64(b"end")?,
        }),
        1 => FootprintRegion::Elems {
            base: ValueId(q.u32(b"base")?),
            lo: q.u64(b"lo")?,
            hi: q.u64(b"hi")?,
        },
        2 => FootprintRegion::LeaseMeta {
            base: ValueId(q.u32(b"base")?),
        },
        3 => FootprintRegion::Field {
            base: ValueId(q.u32(b"base")?),
            offset: q.u32(b"off")?,
        },
        4 => FootprintRegion::Prop {
            base: ValueId(q.u32(b"base")?),
            key: q.u32(b"key")?,
        },
        5 => FootprintRegion::PropsAll {
            base: ValueId(q.u32(b"base")?),
        },
        6 => FootprintRegion::Top,
        other => {
            return Err(SummaryError::UnknownVariant(format!(
                "FootprintRegion kind {}",
                other
            )))
        }
    };
    q.finish()?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec() -> SummaryRecord {
        let mut r = SummaryRecord {
            func_id: FuncId(7),
            name: "kernel".to_string(),
            param_types: vec![Type::F64, Type::I32 { range: Some((0, 64)) }],
            return_type: Type::F64,
            effects: EffectSummary::pure(),
            facts: vec![
                Fact::NonNull(ValueId(1)),
                Fact::IntRange(ValueId(2), 0, 99),
                Fact::ValueType(ValueId(3), Type::ArrayObject(ElemKind::PackedDouble)),
            ],
            callees: vec![FuncId(3), FuncId(1), FuncId(1)],
            code_size_estimate: 4096,
            bytecode_hash: [9u8; 32],
            world: WorldDeps::current(),
            summary_hash: [0u8; 32],
        };
        r.canonicalize();
        r.seal();
        r
    }

    #[test]
    fn round_trip_is_exact() {
        let r = rec();
        let bytes = encode_summary_record(&r);
        let back = decode_summary_record(&bytes).expect("decode");
        assert_eq!(r, back);
        assert_eq!(verify_summary_record(&back), Ok(()));
    }

    #[test]
    fn encoding_is_deterministic() {
        let a = rec();
        let mut b = rec();
        b.facts.reverse();
        b.callees = vec![FuncId(1), FuncId(3)];
        assert_eq!(encode_summary_record(&a), encode_summary_record(&b));
    }

    #[test]
    fn callees_are_sorted_and_deduped() {
        let r = rec();
        assert_eq!(r.callees, vec![FuncId(1), FuncId(3)]);
    }

    #[test]
    fn every_field_participates_in_the_hash() {
        let base = rec();
        let mutations: Vec<(&str, fn(&mut SummaryRecord))> = vec![
            ("name", |r| r.name = "other".into()),
            ("param", |r| r.param_types.push(Type::Bool)),
            ("ret", |r| r.return_type = Type::Bot),
            ("effects", |r| r.effects.may_reenter = true),
            ("facts", |r| r.facts.push(Fact::NoEscape(ValueId(9)))),
            ("callees", |r| r.callees.push(FuncId(42))),
            ("code-size", |r| r.code_size_estimate += 1),
            ("bytecode", |r| r.bytecode_hash = [1u8; 32]),
            ("world", |r| r.world.runtime_abi_version += 1),
            ("func-id", |r| r.func_id = FuncId(8)),
        ];
        for (label, f) in mutations {
            let mut m = base.clone();
            f(&mut m);
            assert_ne!(record_hash(&base), record_hash(&m), "{} must move the hash", label);
        }
    }

    #[test]
    fn tampered_bytes_are_rejected() {
        let r = rec();
        let mut bytes = encode_summary_record(&r);
        let n = bytes.len();
        bytes[n - 1] ^= 0x01;
        let back = decode_summary_record(&bytes).expect("still decodes");
        assert_eq!(
            verify_summary_record(&back),
            Err(SummaryError::HashMismatch)
        );
    }

    #[test]
    fn truncated_and_trailing_input_are_rejected() {
        let r = rec();
        let bytes = encode_summary_record(&r);
        assert!(decode_summary_record(&bytes[..bytes.len() - 3]).is_err());
        let mut extra = bytes.clone();
        extra.extend_from_slice(&[0u8; 4]);
        assert!(decode_summary_record(&extra).is_err());
        assert!(decode_summary_record(&[]).is_err());
    }

    #[test]
    fn wrong_encoding_version_is_rejected() {
        let r = rec();
        let mut bytes = encode_summary_record(&r);
        // The version field is the first field: tag_len(8) | tag | payload_len(8) | payload.
        let payload_at = 8 + b"enc-version".len() + 8;
        bytes[payload_at] = (SUMMARY_ENCODING_VERSION + 1) as u8;
        assert!(matches!(
            decode_summary_record(&bytes),
            Err(SummaryError::UnsupportedVersion(_))
        ));
    }

    #[test]
    fn plain_summary_round_trips_through_the_record() {
        let r = rec();
        let back = r.to_summary();
        assert_eq!(back.func_id, r.func_id);
        assert_eq!(back.name, r.name);
        assert_eq!(back.facts, r.facts);
        assert_eq!(back.bytecode_hash, r.bytecode_hash);
        assert_eq!(back.summary_hash, r.summary_hash);
    }

    // ---- DORADD Phase 1: the canonical footprint section ----

    use crate::ir::pcssa::ids::InstId;

    fn fp_table() -> FootprintTable {
        let mut t = FootprintTable::new();
        let mut reads = BTreeSet::new();
        reads.insert(FootprintRegion::LeaseMeta { base: ValueId(1) });
        reads.insert(FootprintRegion::Lease(LeaseInterval {
            base: ValueId(1),
            start: 0,
            end: 64,
        }));
        t.insert(InstId(2), Footprint::known(reads, BTreeSet::new(), 7));
        let mut writes = BTreeSet::new();
        writes.insert(FootprintRegion::Lease(LeaseInterval {
            base: ValueId(2),
            start: 8,
            end: 16,
        }));
        t.insert(
            InstId(3),
            Footprint::known(BTreeSet::new(), writes, 7),
        );
        t.insert(InstId(4), Footprint::unknown());
        t
    }

    #[test]
    fn footprint_section_round_trips_and_verifies() {
        let t = fp_table();
        let bytes = encode_footprint_section(FuncId(7), &t);
        let section = decode_footprint_section(&bytes).expect("decode");
        assert_eq!(section.func_id, FuncId(7));
        assert_eq!(section.table, t);
        assert_eq!(verify_footprint_section(&section), Ok(()));
        // Deterministic: the same table encodes to the same bytes.
        assert_eq!(bytes, encode_footprint_section(FuncId(7), &t));
    }

    #[test]
    fn footprint_section_pairs_with_its_record() {
        let r = rec();
        let t = fp_table();
        let section = decode_footprint_section(&encode_footprint_section(r.func_id, &t))
            .expect("decode");
        assert_eq!(pair_footprint_section(&r, &section), Ok(()));
        // A section for another function is refused.
        let other = decode_footprint_section(&encode_footprint_section(FuncId(8), &t))
            .expect("decode");
        assert!(pair_footprint_section(&r, &other).is_err());
    }

    #[test]
    fn a_tampered_footprint_section_is_rejected() {
        let t = fp_table();
        let mut bytes = encode_footprint_section(FuncId(7), &t);
        let n = bytes.len();
        bytes[n - 1] ^= 0x01;
        let back = decode_footprint_section(&bytes).expect("still structurally valid");
        assert_eq!(
            verify_footprint_section(&back),
            Err(SummaryError::HashMismatch),
            "an edited section must not verify"
        );
        // Truncation and trailing bytes are decode errors.
        assert!(decode_footprint_section(&bytes[..bytes.len() - 3]).is_err());
        let mut extra = bytes.clone();
        extra.extend_from_slice(&[0u8; 4]);
        assert!(decode_footprint_section(&extra).is_err());
        assert!(decode_footprint_section(&[]).is_err());
    }

    #[test]
    fn a_wrong_footprint_section_version_is_rejected() {
        let t = fp_table();
        let mut bytes = encode_footprint_section(FuncId(7), &t);
        // The version field is the first field: tag_len(8) | tag | payload_len(8) | payload.
        let payload_at = 8 + b"enc-version".len() + 8;
        bytes[payload_at] = (FOOTPRINT_ENCODING_VERSION + 1) as u8;
        assert!(matches!(
            decode_footprint_section(&bytes),
            Err(SummaryError::UnsupportedVersion(_))
        ));
    }

    #[test]
    fn a_malformed_footprint_section_is_rejected() {
        // A complete footprint carrying Top.
        let mut t = FootprintTable::new();
        let mut bad = BTreeSet::new();
        bad.insert(FootprintRegion::Top);
        t.insert(
            InstId(1),
            Footprint::known(bad, BTreeSet::new(), 7),
        );
        assert!(decode_footprint_section(&encode_footprint_section(FuncId(7), &t)).is_err());

        // An unknown footprint carrying regions.
        let mut t2 = FootprintTable::new();
        let mut carried = BTreeSet::new();
        carried.insert(FootprintRegion::LeaseMeta { base: ValueId(1) });
        t2.insert(
            InstId(1),
            Footprint {
                reads: carried,
                writes: BTreeSet::new(),
                epoch: 7,
                complete: false,
            },
        );
        assert!(decode_footprint_section(&encode_footprint_section(FuncId(7), &t2)).is_err());

        // An inverted lease interval.
        let mut t3 = FootprintTable::new();
        let mut inverted = BTreeSet::new();
        inverted.insert(FootprintRegion::Lease(LeaseInterval {
            base: ValueId(1),
            start: 16,
            end: 8,
        }));
        t3.insert(
            InstId(1),
            Footprint::known(BTreeSet::new(), inverted, 7),
        );
        assert!(decode_footprint_section(&encode_footprint_section(FuncId(7), &t3)).is_err());

        // An inverted element interval.
        let mut t4 = FootprintTable::new();
        let mut inverted_elems = BTreeSet::new();
        inverted_elems.insert(FootprintRegion::Elems {
            base: ValueId(1),
            lo: 8,
            hi: 4,
        });
        t4.insert(
            InstId(1),
            Footprint::known(BTreeSet::new(), inverted_elems, 7),
        );
        assert!(decode_footprint_section(&encode_footprint_section(FuncId(7), &t4)).is_err());
    }

    #[test]
    fn an_unknown_footprint_section_entry_round_trips() {
        let mut t = FootprintTable::new();
        t.insert(InstId(1), Footprint::unknown());
        let bytes = encode_footprint_section(FuncId(7), &t);
        let section = decode_footprint_section(&bytes).expect("decode");
        assert!(section.table.get(InstId(1)).expect("entry").is_unknown());
        assert_eq!(verify_footprint_section(&section), Ok(()));
    }

    // ---- DORADD Phase 1a: the footprint field inside the record ----

    /// A record whose effects carry a computed footprint, built the way the
    /// producer builds one: declared regions, licensed by admitted facts.
    fn rec_with_footprint() -> SummaryRecord {
        use crate::ir::pcssa::effects::{emit_declared_footprint, FootprintRegion, LeaseInterval};
        let facts = vec![
            Fact::NonNull(ValueId(1)),
            Fact::StableBacking(ValueId(1)),
            Fact::OwnDataProperty(ValueId(1), PropertyKey::Static(4)),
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
            FootprintRegion::LeaseMeta { base: ValueId(1) },
        ];
        let writes = vec![FootprintRegion::Lease(LeaseInterval {
            base: ValueId(1),
            start: 8,
            end: 16,
        })];
        let mut r = rec();
        r.facts = facts.clone();
        r.effects = r
            .effects
            .clone()
            .with_footprint(emit_declared_footprint(&reads, &writes, &facts, 7));
        r.canonicalize();
        r.seal();
        r
    }

    #[test]
    fn the_footprint_field_round_trips_inside_the_record() {
        let r = rec_with_footprint();
        assert!(r.effects.has_known_footprint());
        let bytes = encode_summary_record(&r);
        let back = decode_summary_record(&bytes).expect("decode");
        assert_eq!(r, back);
        assert_eq!(verify_summary_record(&back), Ok(()));
        assert!(back.effects.has_known_footprint());
        // The decoded regions are the declared ones, byte for byte.
        assert_eq!(back.effects.footprint, r.effects.footprint);
    }

    #[test]
    fn the_unknown_footprint_round_trips_as_the_default() {
        // `EffectSummary::pure()` installs the fail-closed default; it must
        // survive the canonical encoding untouched.
        let r = rec();
        assert!(r.effects.footprint.is_unknown());
        let back = decode_summary_record(&encode_summary_record(&r)).expect("decode");
        assert!(back.effects.footprint.is_unknown());
        assert_eq!(verify_summary_record(&back), Ok(()));
    }

    #[test]
    fn the_footprint_participates_in_the_hash() {
        let base = rec_with_footprint();
        // A narrowed region is a different record.
        let mut narrowed = base.clone();
        let drop_one = narrowed
            .effects
            .footprint
            .reads
            .iter()
            .next()
            .cloned()
            .expect("a read region to drop");
        narrowed.effects.footprint.reads.remove(&drop_one);
        narrowed.seal();
        assert_ne!(record_hash(&base), record_hash(&narrowed));
        // So is a different epoch stamp.
        let mut stale = base.clone();
        stale.effects.footprint.epoch = 6;
        stale.seal();
        assert_ne!(record_hash(&base), record_hash(&stale));
        // And so is widening to the unknown footprint.
        let mut widened = base.clone();
        widened.effects.footprint = Footprint::unknown();
        widened.seal();
        assert_ne!(record_hash(&base), record_hash(&widened));
    }

    #[test]
    fn a_tampered_footprint_is_rejected() {
        let r = rec_with_footprint();
        let bytes = encode_summary_record(&r);
        // The footprint is the last field of the effects payload, so the
        // record's tail is inside it: flipping a tail byte edits a region
        // endpoint and must break the self-hash.
        let mut tampered = bytes.clone();
        let n = tampered.len();
        tampered[n - 1] ^= 0x01;
        let back = decode_summary_record(&tampered).expect("still decodes");
        assert_eq!(verify_summary_record(&back), Err(SummaryError::HashMismatch));
    }

    #[test]
    fn a_version_one_record_is_refused_not_defaulted() {
        // The pre-Phase-1a layout has no footprint field. A version-1
        // record is refused whole rather than decoded with a default
        // footprint that would silently change what the record means.
        let r = rec_with_footprint();
        let mut bytes = encode_summary_record(&r);
        let payload_at = 8 + b"enc-version".len() + 8;
        bytes[payload_at] = 1;
        assert!(matches!(
            decode_summary_record(&bytes),
            Err(SummaryError::UnsupportedVersion(1))
        ));
    }

    #[test]
    fn a_malformed_footprint_inside_the_record_is_refused() {
        // A complete footprint carrying Top is contradictory.
        let mut with_top = rec_with_footprint();
        with_top.effects.footprint.reads.insert(FootprintRegion::Top);
        assert!(decode_summary_record(&encode_summary_record(&with_top)).is_err());
        // So is one with inverted lease endpoints.
        let mut inverted = rec_with_footprint();
        inverted.effects.footprint.writes.insert(FootprintRegion::Lease(
            LeaseInterval {
                base: ValueId(1),
                start: 64,
                end: 0,
            },
        ));
        assert!(decode_summary_record(&encode_summary_record(&inverted)).is_err());
        // And an unknown footprint that claims regions.
        let mut bogus = rec_with_footprint();
        bogus.effects.footprint.complete = false;
        assert!(decode_summary_record(&encode_summary_record(&bogus)).is_err());
    }

    #[test]
    fn an_unknown_footprint_region_kind_is_refused() {
        // The region kind is a closed u8 tag; anything outside it is a
        // decode error, never a guessed region. The payload is a `field`
        // like every encoded region, so the reader sees the tag where it
        // expects one.
        let mut inner = CanonicalWriter::new();
        inner.u8(b"k", 7);
        let mut w = CanonicalWriter::new();
        w.field(b"r", &inner.finish());
        let payload = w.finish();
        let mut r = CanonicalReader::new(&payload);
        assert!(matches!(
            decode_footprint_region(&mut r, b"r"),
            Err(SummaryError::UnknownVariant(_))
        ));
    }

    #[test]
    fn the_record_hash_covers_the_footprint_endpoints() {
        // Two records that differ only in a lease endpoint hash differently:
        // the endpoints are inside the hashed payload, not beside it.
        let base = rec_with_footprint();
        let mut other = base.clone();
        other.effects.footprint.writes.clear();
        other.effects.footprint.writes.insert(FootprintRegion::Lease(
            LeaseInterval {
                base: ValueId(1),
                start: 8,
                end: 24,
            },
        ));
        other.seal();
        assert_ne!(record_hash(&base), record_hash(&other));
    }
}