//! DORADD Phase 1a — the footprint SCHEMA (producer → verifier → artifact).
//!
//! Phase 1a is deliberately the smallest viable increment: the explicit
//! read/write footprint becomes a field of `EffectSummary` (and therefore of
//! `FunctionSummary` and `SummaryRecord`), it is canonically encoded under a
//! bumped record version, it is covered by the record hash, and the decoder
//! fails closed on an unknown, malformed or version-mismatched payload.
//!
//! What Phase 1a does **not** do is change any invalidation or reorder rule:
//! `can_commute` still answers exactly what it answered before the field
//! existed (section E proves it), and the DORADD invalidation relation stays
//! where Phase 0 left it. The footprint is declarative until a later phase
//! admits it, which is why every test here is about the *claim* — who may
//! make it, who checks it, and what happens to a forged one.
//!
//! The sections:
//!
//! * **A** — the schema: the field exists, defaults to the unknown
//!   footprint, and survives every summary boundary.
//! * **B** — the producer: emits from established facts only, and widens
//!   the whole claim rather than dropping an unlicensed region.
//! * **C** — the independent verifier (finding F3): re-derives with its own
//!   implementation and refuses a mismatch, a forged region, a stale epoch
//!   and a malformed claim.
//! * **D** — the canonical encoding: round-trip, version bump,
//!   version-mismatch refusal, tamper, malformed and unknown-variant
//!   refusal, and hash coverage.
//! * **E** — the no-rule-change control.
//! * **F** — overflow-safe interval endpoints.
//! * **G** — Phase 1b: the footprint drives fact invalidation in the
//!   validity checker's effect-conflict path. The admission (a write to a
//!   lease's data bytes does not kill that lease's `StableBacking`; no
//!   write kills a witnessed `NoAlias`) and its fail-closed boundary
//!   (overlapping regions, dynamic keys, unknown footprints, forged
//!   narrow claims and missing witnesses all still kill).
//! * **H** — the refusal-category delta the admission buys, measured with
//!   `memory::measure_footprint_refusals` over corpus-shaped images.

use jx_ir::ir::facts::grammar::{Fact, FactId as GrammarFactId, FuncId};
use jx_ir::ir::facts::validity::{ValidityChecker, ValidityError};
use jx_ir::ir::pcssa::block::{Phi, Terminator};
use jx_ir::ir::pcssa::effects::{
    can_commute, emit_declared_footprint, fact_named_read_regions, fact_observed_regions,
    facts_establish_region, verify_summary_footprint, EffectSummary, Footprint, FootprintError,
    FootprintRegion, FootprintTable, LeaseInterval, Location, LocationSet,
    SummaryFootprintError,
};
use jx_ir::ir::pcssa::ids::{BlockId, EdgeId, InstId, PhiId, ValueId};
use jx_ir::ir::pcssa::memory::{derive_footprints, measure_footprint_refusals, FactSet};
use jx_ir::ir::pcssa::ops::{PcConst, PcOp};
use jx_ir::ir::pcssa::spp_adapter::{
    AffineRelation, BufferDesc, BufferId, Budgets, CpuCaps, EffectClass, FactId, LoopId,
    MemoryAccess, NumericContract, RangeProof, Schedule, SPPRequest, SPPResult, TransformId,
    TypeTag, WorldId,
};
use jx_ir::ir::pcssa::value::ValueDefinition;
use jx_ir::ir::summary::canonical::{
    decode_summary_record, encode_summary_record, record_hash, verify_summary_record,
    SummaryExtras, SummaryRecord, SUMMARY_ENCODING_VERSION,
};
use jx_ir::ir::summary::serialize::{deserialize_summary, serialize_summary, FunctionSummary};
use jx_ir::ir::summary::world_match::WorldDeps;
use jx_ir::ir::types::Type;
use jx_ir::verify::doradd0::verify_footprints;
use jx_ir::verify::spp::{verify_spp_result, verify_spp_result_with_footprints, SppVerifyError};
use jx_ir::verify::PcssaFunction;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// The admitted facts that license a lease interval and one static property
/// key of `ValueId(1)`.
fn licensed_facts() -> Vec<Fact> {
    vec![
        Fact::NonNull(ValueId(1)),
        Fact::StableBacking(ValueId(1)),
        Fact::OwnDataProperty(ValueId(1), jx_ir::ir::pcssa::effects::PropertyKey::Static(4)),
    ]
}

/// A declared read/write inventory every region of which the fixture facts
/// license.
fn licensed_regions() -> (Vec<FootprintRegion>, Vec<FootprintRegion>) {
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
    (reads, writes)
}

/// The producer's output for the licensed fixture, at epoch 7.
fn produced_footprint() -> Footprint {
    let (reads, writes) = licensed_regions();
    emit_declared_footprint(&reads, &writes, &licensed_facts(), 7)
}

/// A plain summary whose effects carry the produced footprint.
fn summary_with_footprint() -> FunctionSummary {
    FunctionSummary {
        func_id: FuncId(3),
        name: "kernel".to_string(),
        param_types: vec![Type::F64],
        return_type: Type::F64,
        effects: EffectSummary::pure().with_footprint(produced_footprint()),
        facts: licensed_facts(),
        bytecode_hash: [9u8; 32],
        summary_hash: [0u8; 32],
    }
}

/// A canonical record shaped like a Float64Array kernel summary, carrying
/// the produced footprint.
fn record_with_footprint() -> SummaryRecord {
    let plain = summary_with_footprint();
    let extras = SummaryExtras {
        callees: vec![FuncId(1)],
        code_size_estimate: 4096,
        world: WorldDeps::current(),
    };
    let mut rec = SummaryRecord::from_summary(&plain, &extras);
    rec.canonicalize();
    rec.seal();
    rec
}

// ---------------------------------------------------------------------------
// A — the schema
// ---------------------------------------------------------------------------

#[test]
fn the_footprint_field_defaults_to_the_unknown_footprint() {
    // `EffectSummary::pure()` is what every producer that has not computed a
    // footprint installs. The default must be the fail-closed one: it
    // overlaps everything and proves nothing.
    let e = EffectSummary::pure();
    assert!(e.footprint.is_unknown());
    assert!(!e.has_known_footprint());
    assert!(e.footprint.write_kills_read(&produced_footprint(), &|_, _| false));
}

#[test]
fn the_field_is_reachable_on_the_function_summary() {
    let s = summary_with_footprint();
    assert!(s.effects.has_known_footprint());
    // It survives the plain bincode path the artifact format uses.
    let back = deserialize_summary(&serialize_summary(&s)).expect("decodes");
    assert_eq!(s, back);
    assert!(back.effects.has_known_footprint());
    assert_eq!(back.effects.footprint, produced_footprint());
}

#[test]
fn the_field_survives_the_record_boundary() {
    let plain = summary_with_footprint();
    let extras = SummaryExtras {
        callees: vec![],
        code_size_estimate: 0,
        world: WorldDeps::current(),
    };
    let rec = SummaryRecord::from_summary(&plain, &extras);
    assert_eq!(rec.effects.footprint, produced_footprint());
    assert_eq!(rec.to_summary().effects.footprint, produced_footprint());
}

#[test]
fn a_plain_summary_keeps_the_unknown_footprint() {
    let plain = FunctionSummary {
        func_id: FuncId(1),
        name: "plain".to_string(),
        param_types: vec![Type::I32 { range: None }],
        return_type: Type::I32 { range: None },
        effects: EffectSummary::pure(),
        facts: vec![Fact::ExactInteger(ValueId(1))],
        bytecode_hash: [0u8; 32],
        summary_hash: [1u8; 32],
    };
    assert!(plain.effects.footprint.is_unknown());
    let back = deserialize_summary(&serialize_summary(&plain)).expect("decodes");
    assert!(back.effects.footprint.is_unknown());
}

// ---------------------------------------------------------------------------
// B — the producer
// ---------------------------------------------------------------------------

#[test]
fn the_producer_emits_every_declared_licensed_region() {
    let (reads, writes) = licensed_regions();
    let fp = emit_declared_footprint(&reads, &writes, &licensed_facts(), 7);
    assert!(!fp.is_unknown());
    assert_eq!(fp.reads.len(), reads.len());
    assert_eq!(fp.writes.len(), writes.len());
    assert_eq!(fp.epoch, 7);
}

#[test]
fn one_unlicensed_region_widens_the_whole_claim() {
    // A producer must not drop the region it cannot prove: it must forget
    // the whole footprint. Dropping it would be the narrowed claim.
    let (mut reads, writes) = licensed_regions();
    reads.push(FootprintRegion::Prop {
        base: ValueId(1),
        key: 99, // no admitted own-data-property fact for this key
    });
    let fp = emit_declared_footprint(&reads, &writes, &licensed_facts(), 7);
    assert!(fp.is_unknown());
}

#[test]
fn a_static_key_fact_never_licenses_the_whole_property_set() {
    let facts = licensed_facts();
    assert!(!facts_establish_region(
        &facts,
        &FootprintRegion::PropsAll { base: ValueId(1) }
    ));
    // A dynamic key does, and then licenses no single key.
    let dynamic = vec![
        Fact::NonNull(ValueId(1)),
        Fact::OwnDataProperty(ValueId(1), jx_ir::ir::pcssa::effects::PropertyKey::Dynamic),
    ];
    assert!(facts_establish_region(
        &dynamic,
        &FootprintRegion::PropsAll { base: ValueId(1) }
    ));
    assert!(!facts_establish_region(
        &dynamic,
        &FootprintRegion::Prop {
            base: ValueId(1),
            key: 4
        }
    ));
}

#[test]
fn a_lease_interval_needs_both_non_null_and_stable_backing() {
    let region = FootprintRegion::Lease(LeaseInterval {
        base: ValueId(1),
        start: 0,
        end: 64,
    });
    assert!(!facts_establish_region(&[Fact::NonNull(ValueId(1))], &region));
    assert!(!facts_establish_region(&[Fact::StableBacking(ValueId(1))], &region));
    assert!(facts_establish_region(
        &[Fact::NonNull(ValueId(1)), Fact::StableBacking(ValueId(1))],
        &region
    ));
}

#[test]
fn the_facts_name_a_read_half_and_never_a_write() {
    let named = fact_named_read_regions(&licensed_facts());
    assert!(named.contains(&FootprintRegion::Prop {
        base: ValueId(1),
        key: 4
    }));
    assert!(named.contains(&FootprintRegion::LeaseMeta { base: ValueId(1) }));
    // A fact set cannot prove that a function writes nothing, so the named
    // set is only ever a read half.
    let fp = Footprint::known(named, BTreeSet::new(), 0);
    assert!(fp.writes.is_empty());
}

#[test]
fn an_empty_declaration_is_a_complete_pure_claim() {
    let fp = emit_declared_footprint(&[], &[], &licensed_facts(), 7);
    assert!(!fp.is_unknown());
    assert!(fp.reads.is_empty() && fp.writes.is_empty());
    assert_eq!(verify_summary_footprint(&fp, &licensed_facts(), 7), Ok(()));
}

// ---------------------------------------------------------------------------
// C — the independent verifier (F3)
// ---------------------------------------------------------------------------

#[test]
fn the_verifier_admits_the_producers_own_output() {
    let fp = produced_footprint();
    assert_eq!(verify_summary_footprint(&fp, &licensed_facts(), 7), Ok(()));
}

#[test]
fn the_verifier_admits_the_unknown_footprint_for_free() {
    // Fail-closed is free: an honest producer is never punished for it.
    assert_eq!(verify_summary_footprint(&Footprint::unknown(), &[], 0), Ok(()));
    assert_eq!(
        verify_summary_footprint(&Footprint::unknown(), &licensed_facts(), 99),
        Ok(())
    );
}

#[test]
fn the_verifier_refuses_a_forged_region() {
    // A complete claim carrying a region the facts do not establish.
    let mut reads = BTreeSet::new();
    reads.insert(FootprintRegion::Prop {
        base: ValueId(1),
        key: 99,
    });
    let forged = Footprint::known(reads, BTreeSet::new(), 7);
    assert_eq!(
        verify_summary_footprint(&forged, &licensed_facts(), 7),
        Err(SummaryFootprintError::UnlicensedRegion {
            region: FootprintRegion::Prop {
                base: ValueId(1),
                key: 99
            }
        })
    );
}

#[test]
fn the_verifier_refuses_a_forged_lease_interval() {
    // The right base, but no admitted StableBacking: the lease could move.
    let mut writes = BTreeSet::new();
    writes.insert(FootprintRegion::Lease(LeaseInterval {
        base: ValueId(1),
        start: 0,
        end: 64,
    }));
    let forged = Footprint::known(BTreeSet::new(), writes, 7);
    assert_eq!(
        verify_summary_footprint(&forged, &[Fact::NonNull(ValueId(1))], 7),
        Err(SummaryFootprintError::UnlicensedRegion {
            region: FootprintRegion::Lease(LeaseInterval {
                base: ValueId(1),
                start: 0,
                end: 64
            })
        })
    );
}

#[test]
fn the_verifier_refuses_a_stale_epoch() {
    let fp = produced_footprint();
    assert_eq!(
        verify_summary_footprint(&fp, &licensed_facts(), 6),
        Err(SummaryFootprintError::StaleEpoch {
            claimed: 7,
            expected: 6
        })
    );
}

#[test]
fn the_verifier_refuses_a_malformed_complete_claim() {
    // A complete footprint carrying Top is contradictory.
    let mut with_top = produced_footprint();
    with_top.reads.insert(FootprintRegion::Top);
    assert!(matches!(
        verify_summary_footprint(&with_top, &licensed_facts(), 7),
        Err(SummaryFootprintError::Malformed(
            FootprintError::KnownContainsTop { .. }
        ))
    ));
    // Inverted lease endpoints.
    let mut inverted = produced_footprint();
    inverted.writes.insert(FootprintRegion::Lease(LeaseInterval {
        base: ValueId(1),
        start: 64,
        end: 0,
    }));
    assert!(matches!(
        verify_summary_footprint(&inverted, &licensed_facts(), 7),
        Err(SummaryFootprintError::Malformed(
            FootprintError::InvertedInterval { .. }
        ))
    ));
}

#[test]
fn the_verifier_re_derives_rather_than_trusting_the_producer() {
    // The verifier folds the facts in the opposite direction from the
    // producer: it collects the licensed bases, static keys and
    // dynamic-key bases first, then checks every claimed region against
    // those sets. A claim that the producer built is admitted; the same
    // regions under a different epoch are stale, not wrong — which proves
    // the epoch clause and the licensing scan are independent checks.
    let fp = produced_footprint();
    assert_eq!(verify_summary_footprint(&fp, &licensed_facts(), 7), Ok(()));
    let mut shifted = fp.clone();
    shifted.epoch = 8;
    assert_eq!(
        verify_summary_footprint(&shifted, &licensed_facts(), 7),
        Err(SummaryFootprintError::StaleEpoch {
            claimed: 8,
            expected: 7
        })
    );
}

#[test]
fn the_two_independent_implementations_agree_on_every_licensed_shape() {
    // Every region shape the schema has, licensed by the facts that license
    // it: the producer's output is admitted by the verifier's own fold.
    let facts = vec![
        Fact::NonNull(ValueId(1)),
        Fact::StableBacking(ValueId(1)),
        Fact::OwnDataProperty(ValueId(1), jx_ir::ir::pcssa::effects::PropertyKey::Static(2)),
        Fact::OwnDataProperty(ValueId(2), jx_ir::ir::pcssa::effects::PropertyKey::Dynamic),
    ];
    let reads = vec![
        FootprintRegion::Lease(LeaseInterval {
            base: ValueId(1),
            start: 0,
            end: 64,
        }),
        FootprintRegion::Elems {
            base: ValueId(1),
            lo: 0,
            hi: 8,
        },
        FootprintRegion::LeaseMeta { base: ValueId(1) },
        FootprintRegion::Field {
            base: ValueId(1),
            offset: 16,
        },
        FootprintRegion::Prop {
            base: ValueId(1),
            key: 2,
        },
        FootprintRegion::PropsAll { base: ValueId(2) },
    ];
    let writes = vec![
        FootprintRegion::Lease(LeaseInterval {
            base: ValueId(1),
            start: 8,
            end: 16,
        }),
        FootprintRegion::Elems {
            base: ValueId(1),
            lo: 0,
            hi: 1,
        },
    ];
    let fp = emit_declared_footprint(&reads, &writes, &facts, 11);
    assert!(!fp.is_unknown());
    assert_eq!(verify_summary_footprint(&fp, &facts, 11), Ok(()));
    // The same claim under a different epoch is stale, not wrong.
    assert_eq!(
        verify_summary_footprint(&fp, &facts, 12),
        Err(SummaryFootprintError::StaleEpoch {
            claimed: 11,
            expected: 12
        })
    );
}

#[test]
fn a_claim_the_verifier_cannot_re_derive_is_refused_not_repaired() {
    // The verifier's boundary, stated honestly: it refuses what it can
    // re-derive — an unlicensed region, a stale epoch, a malformed shape.
    // A claim whose every region is licensed and whose epoch matches is
    // admitted, because the declaration itself is the completeness
    // statement and Phase 1a adds no rule that would consume it. What the
    // verifier never does is silently *repair* a claim it dislikes.
    let fp = produced_footprint();
    assert_eq!(verify_summary_footprint(&fp, &licensed_facts(), 7), Ok(()));
    // Refusal, not repair: the refused claim is returned unchanged.
    let mut forged = fp.clone();
    forged.reads.insert(FootprintRegion::Prop {
        base: ValueId(1),
        key: 99,
    });
    let before = forged.clone();
    assert!(verify_summary_footprint(&forged, &licensed_facts(), 7).is_err());
    assert_eq!(forged, before, "a refusal must not rewrite the claim");
}

// ---------------------------------------------------------------------------
// D — the canonical encoding
// ---------------------------------------------------------------------------

#[test]
fn the_encoding_version_was_bumped_for_the_new_field() {
    // Version 1 is the pre-Phase-1a layout, which has no footprint field.
    assert_eq!(SUMMARY_ENCODING_VERSION, 2);
}

#[test]
fn the_footprint_round_trips_through_the_canonical_record() {
    let rec = record_with_footprint();
    assert!(rec.effects.has_known_footprint());
    let bytes = encode_summary_record(&rec);
    let back = decode_summary_record(&bytes).expect("decodes");
    assert_eq!(rec, back);
    assert_eq!(verify_summary_record(&back), Ok(()));
    assert!(back.effects.has_known_footprint());
    assert_eq!(back.effects.footprint, produced_footprint());
}

#[test]
fn the_unknown_footprint_round_trips_as_the_default() {
    let mut rec = record_with_footprint();
    rec.effects = EffectSummary::pure();
    rec.seal();
    assert!(rec.effects.footprint.is_unknown());
    let back = decode_summary_record(&encode_summary_record(&rec)).expect("decodes");
    assert!(back.effects.footprint.is_unknown());
    assert_eq!(verify_summary_record(&back), Ok(()));
}

#[test]
fn a_version_one_record_is_refused_not_defaulted() {
    // A record written by the pre-Phase-1a encoder has no footprint field.
    // It must be refused whole, never decoded with a silently-defaulted
    // footprint that would change what the record means.
    let rec = record_with_footprint();
    let mut bytes = encode_summary_record(&rec);
    // The version field is the first field:
    // tag_len(8) | tag | payload_len(8) | payload.
    let payload_at = 8 + b"enc-version".len() + 8;
    bytes[payload_at] = 1;
    assert!(matches!(
        decode_summary_record(&bytes),
        Err(jx_ir::ir::summary::serialize::SummaryError::UnsupportedVersion(1))
    ));
}

#[test]
fn a_record_whose_footprint_field_was_dropped_is_refused() {
    // The footprint field is mandatory in version 2: renaming its tag makes
    // the decoder see a field it does not know where it expects the
    // footprint, which is a tag mismatch — never a default.
    let rec = record_with_footprint();
    let mut bytes = encode_summary_record(&rec);
    // The footprint tag is length-prefixed, so match the prefix too: that
    // makes the needle unambiguous against any payload byte string.
    let mut needle = Vec::new();
    needle.extend_from_slice(&(b"footprint".len() as u64).to_le_bytes());
    needle.extend_from_slice(b"footprint");
    let at = find_unique(&bytes, &needle).expect("the effects footprint tag");
    // Corrupt the tag's last byte: the decoder now sees a field it does not
    // know where it expects the footprint, which is a tag mismatch — never
    // a silently-defaulted footprint.
    bytes[at + needle.len() - 1] = b'X';
    assert!(decode_summary_record(&bytes).is_err());
}

#[test]
fn a_tampered_footprint_endpoint_is_refused() {
    let rec = record_with_footprint();
    let bytes = encode_summary_record(&rec);
    // The footprint is the last field of the effects payload, so the tail of
    // the record is inside it: flipping a tail byte edits a region endpoint.
    let mut tampered = bytes.clone();
    let n = tampered.len();
    tampered[n - 1] ^= 0x01;
    let back = decode_summary_record(&tampered).expect("still decodes");
    assert_eq!(
        verify_summary_record(&back),
        Err(jx_ir::ir::summary::serialize::SummaryError::HashMismatch)
    );
}

#[test]
fn a_malformed_footprint_inside_the_record_is_refused() {
    // A complete footprint carrying Top.
    let mut with_top = record_with_footprint();
    with_top.effects.footprint.reads.insert(FootprintRegion::Top);
    assert!(decode_summary_record(&encode_summary_record(&with_top)).is_err());
    // Inverted lease endpoints.
    let mut inverted = record_with_footprint();
    inverted.effects.footprint.writes.insert(FootprintRegion::Lease(
        LeaseInterval {
            base: ValueId(1),
            start: 64,
            end: 0,
        },
    ));
    assert!(decode_summary_record(&encode_summary_record(&inverted)).is_err());
    // An unknown footprint that claims regions.
    let mut bogus = record_with_footprint();
    bogus.effects.footprint.complete = false;
    assert!(decode_summary_record(&encode_summary_record(&bogus)).is_err());
}

#[test]
fn the_record_hash_covers_the_footprint() {
    let base = record_with_footprint();
    // A dropped region.
    let mut narrowed = base.clone();
    let drop_one = narrowed
        .effects
        .footprint
        .reads
        .iter()
        .next()
        .cloned()
        .expect("a read region");
    narrowed.effects.footprint.reads.remove(&drop_one);
    narrowed.seal();
    assert_ne!(record_hash(&base), record_hash(&narrowed));
    // A different epoch stamp.
    let mut stale = base.clone();
    stale.effects.footprint.epoch = 6;
    stale.seal();
    assert_ne!(record_hash(&base), record_hash(&stale));
    // Widening to the unknown footprint.
    let mut widened = base.clone();
    widened.effects.footprint = Footprint::unknown();
    widened.seal();
    assert_ne!(record_hash(&base), record_hash(&widened));
    // A different lease endpoint.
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

#[test]
fn the_encoding_is_deterministic_with_a_footprint() {
    // The region sets are BTreeSets, so the bytes never depend on the order
    // the producer happened to declare the regions in.
    let a = record_with_footprint();
    let (mut reads, mut writes) = licensed_regions();
    reads.reverse();
    writes.reverse();
    let mut b = a.clone();
    b.effects = EffectSummary::pure().with_footprint(emit_declared_footprint(
        &reads,
        &writes,
        &licensed_facts(),
        7,
    ));
    b.seal();
    assert_eq!(encode_summary_record(&a), encode_summary_record(&b));
}

// ---------------------------------------------------------------------------
// E — the no-rule-change control
// ---------------------------------------------------------------------------

#[test]
fn attaching_a_footprint_does_not_change_the_reorder_rule() {
    // Phase 1a changes no invalidation or reorder rule: `can_commute` must
    // answer exactly what it answered before the field existed, whether or
    // not a footprint is attached.
    let mut w = EffectSummary::pure();
    w.writes.insert(Location::Field(ValueId(1), 0));
    let mut r = EffectSummary::pure();
    r.reads.insert(Location::Field(ValueId(1), 0));
    let plain_w = w.clone();
    let plain_r = r.clone();
    let fp_w = w.with_footprint(produced_footprint());
    let fp_r = r.with_footprint(produced_footprint());
    assert_eq!(
        can_commute(&plain_w, &plain_r),
        can_commute(&fp_w, &fp_r),
        "a footprint must not license a reorder"
    );
    assert!(!can_commute(&fp_w, &fp_r), "the W/R hazard still holds");
    // Two writes to one field still do not commute (the Phase-0 WAW fix).
    assert!(!can_commute(&fp_w, &fp_w));
    // And a proved-disjoint pair still does.
    let mut other = EffectSummary::pure();
    other.writes.insert(Location::Field(ValueId(1), 8));
    assert!(can_commute(&fp_w, &other.with_footprint(produced_footprint())));
}

#[test]
fn the_coarse_location_sets_are_untouched() {
    // The footprint is additive: the coarse read/write location sets a
    // summary already carried are exactly what they were.
    let e = EffectSummary::pure().with_footprint(produced_footprint());
    assert!(e.reads.is_empty());
    assert!(e.writes.is_empty());
    assert!(!e.may_gc());
    assert!(!e.is_observable());
    let mut top = EffectSummary::pure();
    top.reads = LocationSet::top();
    top.writes = LocationSet::top();
    assert!(top.with_footprint(produced_footprint()).reads.is_top());
}

// ---------------------------------------------------------------------------
// F — overflow-safe endpoints
// ---------------------------------------------------------------------------

#[test]
fn an_overflowing_interval_has_no_representable_end() {
    // `start + len` overflowing u64 has no representable end: the
    // constructor refuses it and the caller must fail closed rather than
    // wrap to a narrow interval.
    assert_eq!(LeaseInterval::new(ValueId(1), u64::MAX, 1), None);
    assert_eq!(LeaseInterval::new(ValueId(1), u64::MAX, u64::MAX), None);
    let ok = LeaseInterval::new(ValueId(1), 8, 56).expect("in range");
    assert_eq!((ok.start, ok.end), (8, 64));
    assert_eq!(ok.len(), 56);
}

#[test]
fn half_open_disjointness_is_exact() {
    let a = LeaseInterval::new(ValueId(1), 0, 8).expect("ok");
    let b = LeaseInterval::new(ValueId(1), 8, 16).expect("ok");
    // Touching endpoints share no byte.
    assert!(a.is_disjoint(&b));
    assert!(b.is_disjoint(&a));
    assert!(!a.overlaps(&b));
    let c = LeaseInterval::new(ValueId(1), 7, 9).expect("ok");
    assert!(a.overlaps(&c));
    // An empty interval is disjoint from everything, including itself.
    let empty = LeaseInterval::new(ValueId(1), 8, 0).expect("ok");
    assert!(empty.is_empty());
    assert!(empty.is_disjoint(&empty));
}

// ---------------------------------------------------------------------------
// G — Phase 1b: the footprint drives fact invalidation
// ---------------------------------------------------------------------------

/// A chain CFG 0 -> 1 (idom 0->0, 1->0) with one instruction per block, the
/// smallest image the validity checker's positional checks accept.
fn phase1b_checker() -> ValidityChecker {
    let mut idom = HashMap::new();
    idom.insert(BlockId(0), BlockId(0));
    idom.insert(BlockId(1), BlockId(0));
    let mut c = ValidityChecker::new();
    c.dominators = jx_ir::ir::facts::validity::DominatorTree::from_idom(idom);
    c.set_runtime_preconditions(BTreeSet::new());
    c
}

/// A quiet summary (passes the producer's admissibility gate) whose computed
/// footprint writes exactly `writes` and reads exactly `reads`.
fn quiet_footprint(reads: Vec<FootprintRegion>, writes: Vec<FootprintRegion>) -> EffectSummary {
    let fp = Footprint::known(
        reads.into_iter().collect(),
        writes.into_iter().collect(),
        7,
    );
    EffectSummary::pure().with_footprint(fp)
}

fn lease_region(base: u32, start: u64, len: u64) -> FootprintRegion {
    FootprintRegion::Lease(LeaseInterval::new(ValueId(base), start, len).expect("no overflow"))
}

/// The two decided families name exactly the regions the write side needs.
#[test]
fn the_observed_regions_are_the_write_side_of_the_named_reads() {
    // `StableBacking` observes the lease *lifetime* — the same region the
    // fact names as a read, because observing the metadata is what keeps
    // the fact alive across a data-byte write.
    assert_eq!(
        fact_observed_regions(&Fact::StableBacking(ValueId(1))),
        Some(vec![FootprintRegion::LeaseMeta { base: ValueId(1) }])
    );
    // A witnessed non-alias pair has no observed region: identity is
    // immutable in SSA, so no write can invalidate it.
    assert_eq!(
        fact_observed_regions(&Fact::NoAlias(ValueId(1), ValueId(2))),
        Some(vec![])
    );
    // Every other family keeps the Phase-0 rules.
    for f in [
        Fact::MemoryDependenceFree(InstId(3)),
        Fact::FPReassoc(InstId(3)),
        Fact::ExactInteger(ValueId(1)),
        Fact::InBounds(ValueId(1), 0, 8),
        Fact::CallTarget(ValueId(1), FuncId(2)),
        Fact::NoEscape(ValueId(1)),
        Fact::ShapeFact(ValueId(1), jx_ir::ssa::braun::ShapeId(1)),
    ] {
        assert_eq!(fact_observed_regions(&f), None, "{f:?} must stay on Phase 0");
    }
}

#[test]
fn a_data_byte_write_does_not_kill_the_leases_stable_backing() {
    // The admission win, end to end through the validity checker: a store
    // into `[8,16)` of value 1's lease leaves `StableBacking(1)` valid.
    let mut c = phase1b_checker();
    c.value_blocks.insert(ValueId(1), BlockId(0));
    c.inst_blocks.insert(InstId(20), BlockId(1));
    c.effects.insert(
        InstId(20),
        quiet_footprint(
            vec![FootprintRegion::LeaseMeta { base: ValueId(1) }],
            vec![lease_region(1, 8, 8)],
        ),
    );
    assert!(c.check(&Fact::StableBacking(ValueId(1)), InstId(20)).is_ok());
}

#[test]
fn every_overlapping_region_shape_kills_stable_backing() {
    // Overlapping stays conservative: the lease metadata itself (a
    // detach/resize/free), an element store (which can grow the backing), a
    // property write (which can be a `length` write), a dynamic key (which
    // covers every key and the element store), a write through an
    // unwitnessed base, and `Top`.
    let killers: Vec<Vec<FootprintRegion>> = vec![
        vec![FootprintRegion::LeaseMeta { base: ValueId(1) }],
        vec![FootprintRegion::Elems { base: ValueId(1), lo: 0, hi: 4 }],
        vec![FootprintRegion::PropsAll { base: ValueId(1) }],
        vec![FootprintRegion::Prop { base: ValueId(1), key: 3 }],
        vec![lease_region(2, 8, 8)],
        vec![FootprintRegion::Top],
    ];
    for w in killers {
        let mut c = phase1b_checker();
        c.value_blocks.insert(ValueId(1), BlockId(0));
        c.inst_blocks.insert(InstId(20), BlockId(1));
        c.effects
            .insert(InstId(20), quiet_footprint(vec![], w.clone()));
        assert!(
            matches!(
                c.check(&Fact::StableBacking(ValueId(1)), InstId(20)),
                Err(ValidityError::EffectConflict { .. })
            ),
            "write {w:?} must kill StableBacking"
        );
    }
}

#[test]
fn a_dynamic_key_is_never_narrowed_to_a_static_one() {
    // The fail-closed narrowing rule, at the invalidation level: a store
    // through a dynamic key writes `PropsAll`, which overlaps the lease
    // metadata of its base — a `length` write can resize — so
    // `StableBacking` dies. A store through a *static* key that is not an
    // own-data-property fact is widened the same way.
    let mut c = phase1b_checker();
    c.value_blocks.insert(ValueId(1), BlockId(0));
    c.inst_blocks.insert(InstId(20), BlockId(1));
    c.effects.insert(
        InstId(20),
        quiet_footprint(vec![], vec![FootprintRegion::PropsAll { base: ValueId(1) }]),
    );
    assert!(matches!(
        c.check(&Fact::StableBacking(ValueId(1)), InstId(20)),
        Err(ValidityError::EffectConflict { .. })
    ));
    // A dynamic key also covers a single static key of the same base, so a
    // `Prop` read of that base cannot survive it either — checked through
    // the region relation the validity rule uses.
    let dyn_write = Footprint::known(
        BTreeSet::new(),
        [FootprintRegion::PropsAll { base: ValueId(1) }].into_iter().collect(),
        7,
    );
    assert!(dyn_write.kills_region(&FootprintRegion::Prop { base: ValueId(1), key: 0 }, &|_, _| false));
    assert!(dyn_write.kills_region(&lease_region(1, 0, 8), &|_, _| false));
}

#[test]
fn an_unknown_footprint_kills_exactly_as_phase_0_did() {
    // No computed footprint: the Phase-0 rules stand, in both directions.
    let mut c = phase1b_checker();
    c.value_blocks.insert(ValueId(1), BlockId(0));
    c.value_blocks.insert(ValueId(2), BlockId(0));
    c.inst_blocks.insert(InstId(20), BlockId(1));
    c.admit_no_alias(ValueId(1), ValueId(2));
    // A re-entering instruction with the default (unknown) footprint.
    let mut reenter = EffectSummary::pure();
    reenter.may_reenter = true;
    c.effects.insert(InstId(20), reenter);
    assert!(matches!(
        c.check(&Fact::StableBacking(ValueId(1)), InstId(20)),
        Err(ValidityError::EffectConflict { .. })
    ));
    assert!(matches!(
        c.check(&Fact::NoAlias(ValueId(1), ValueId(2)), InstId(20)),
        Err(ValidityError::EffectConflict { .. })
    ));
    // A quiet instruction with the default footprint: no conflict — the
    // pre-Phase-1b answer, unchanged.
    c.effects.insert(InstId(20), EffectSummary::pure());
    assert!(c.check(&Fact::StableBacking(ValueId(1)), InstId(20)).is_ok());
    assert!(c.check(&Fact::NoAlias(ValueId(1), ValueId(2)), InstId(20)).is_ok());
    // A missing summary is the top effect: fail closed.
    c.effects.remove(&InstId(20));
    assert!(matches!(
        c.check(&Fact::StableBacking(ValueId(1)), InstId(20)),
        Err(ValidityError::EffectConflict { .. })
    ));
    assert!(matches!(
        c.check(&Fact::NoAlias(ValueId(1), ValueId(2)), InstId(20)),
        Err(ValidityError::EffectConflict { .. })
    ));
}

#[test]
fn a_forged_narrow_claim_beside_dirty_flags_is_refused() {
    // The gate: a "complete" footprint beside re-entry, user code, a
    // throw, a safepoint or a coarse top write set never reaches the
    // footprint path, so the Phase-0 kill triggers still fire.
    let narrow = vec![lease_region(1, 8, 8)];
    let poisons: Vec<(&str, EffectSummary)> = vec![
        ("re-entry", {
            let mut e = quiet_footprint(vec![], narrow.clone());
            e.may_reenter = true;
            e
        }),
        ("user code", {
            let mut e = quiet_footprint(vec![], narrow.clone());
            e.may_call_user_code = true;
            e
        }),
        ("host call", {
            let mut e = quiet_footprint(vec![], narrow.clone());
            e.may_call_host = true;
            e
        }),
        ("throw", {
            let mut e = quiet_footprint(vec![], narrow.clone());
            e.may_throw = true;
            e
        }),
        ("safepoint", {
            let mut e = quiet_footprint(vec![], narrow.clone());
            e.may_safepoint = true;
            e
        }),
        ("top writes", {
            let mut e = quiet_footprint(vec![], narrow.clone());
            e.writes = LocationSet::top();
            e
        }),
    ];
    for (name, poisoned) in poisons {
        assert!(
            !poisoned.footprint_admits_invalidation(),
            "{name}: the gate must refuse a poisoned summary"
        );
        let mut c = phase1b_checker();
        c.value_blocks.insert(ValueId(1), BlockId(0));
        c.value_blocks.insert(ValueId(2), BlockId(0));
        c.inst_blocks.insert(InstId(20), BlockId(1));
        c.admit_no_alias(ValueId(1), ValueId(2));
        c.effects.insert(InstId(20), poisoned);
        // Where Phase 0 has a kill trigger for the family, the fact dies
        // despite the narrow claim.
        if name == "re-entry" || name == "user code" || name == "host call" {
            assert!(
                matches!(
                    c.check(&Fact::NoAlias(ValueId(1), ValueId(2)), InstId(20)),
                    Err(ValidityError::EffectConflict { .. })
                ),
                "{name}: NoAlias must still die"
            );
        }
        if name == "re-entry" {
            assert!(
                matches!(
                    c.check(&Fact::StableBacking(ValueId(1)), InstId(20)),
                    Err(ValidityError::EffectConflict { .. })
                ),
                "{name}: StableBacking must still die"
            );
        }
    }
    // The identical narrow footprint beside clean flags is admitted — the
    // gate, not the region set, is the defense.
    let mut c = phase1b_checker();
    c.value_blocks.insert(ValueId(1), BlockId(0));
    c.value_blocks.insert(ValueId(2), BlockId(0));
    c.inst_blocks.insert(InstId(20), BlockId(1));
    c.admit_no_alias(ValueId(1), ValueId(2));
    c.effects
        .insert(InstId(20), quiet_footprint(vec![], narrow));
    assert!(c.check(&Fact::StableBacking(ValueId(1)), InstId(20)).is_ok());
    assert!(c.check(&Fact::NoAlias(ValueId(1), ValueId(2)), InstId(20)).is_ok());
}

#[test]
fn a_missing_witness_kills_and_the_witness_saves_the_fact() {
    // Unwitnessed disjointness is a kill: a write through value 2 overlaps
    // every region of value 1 until an admitted `NoAlias(1, 2)` proves the
    // bases distinct.
    let mut c = phase1b_checker();
    c.value_blocks.insert(ValueId(1), BlockId(0));
    c.inst_blocks.insert(InstId(20), BlockId(1));
    c.effects
        .insert(InstId(20), quiet_footprint(vec![], vec![lease_region(2, 8, 8)]));
    assert!(matches!(
        c.check(&Fact::StableBacking(ValueId(1)), InstId(20)),
        Err(ValidityError::EffectConflict { .. })
    ));
    c.admit_no_alias(ValueId(1), ValueId(2));
    assert!(c.check(&Fact::StableBacking(ValueId(1)), InstId(20)).is_ok());
    // A witness about a third value proves nothing about this pair.
    c.admit_no_alias(ValueId(1), ValueId(3));
    c.effects
        .insert(InstId(20), quiet_footprint(vec![], vec![lease_region(4, 8, 8)]));
    assert!(matches!(
        c.check(&Fact::StableBacking(ValueId(1)), InstId(20)),
        Err(ValidityError::EffectConflict { .. })
    ));
}

#[test]
fn no_write_kills_a_witnessed_no_alias() {
    // The second half of the admission: identity is immutable in SSA, so a
    // store through either base of a witnessed pair — or through `Top` —
    // cannot make the two values alias.
    let mut c = phase1b_checker();
    c.value_blocks.insert(ValueId(1), BlockId(0));
    c.value_blocks.insert(ValueId(2), BlockId(0));
    c.inst_blocks.insert(InstId(20), BlockId(1));
    c.admit_no_alias(ValueId(1), ValueId(2));
    for w in [
        vec![lease_region(1, 0, 64)],
        vec![lease_region(2, 0, 64)],
        vec![FootprintRegion::Elems { base: ValueId(2), lo: 0, hi: 8 }],
        vec![FootprintRegion::PropsAll { base: ValueId(1) }],
        vec![FootprintRegion::Top],
    ] {
        c.effects.insert(InstId(20), quiet_footprint(vec![], w.clone()));
        assert!(
            c.check(&Fact::NoAlias(ValueId(1), ValueId(2)), InstId(20)).is_ok(),
            "write {w:?} must not kill a witnessed NoAlias"
        );
    }
}

#[test]
fn the_footprint_path_can_only_strengthen_the_phase_0_answer() {
    // The soundness invariant, stated as a property: whenever the gate
    // admits a footprint, the Phase-0 rule for that family already answers
    // "no conflict" (the gate excludes every Phase-0 kill trigger), so the
    // footprint relation can add kills but never remove one.
    let gate_pass = EffectSummary::pure().with_footprint(Footprint::pure(7));
    assert!(gate_pass.footprint_admits_invalidation());
    assert!(!gate_pass.is_observable() && !gate_pass.may_throw && !gate_pass.may_safepoint);
    // A store into the lease's data bytes: Phase 0 sees a quiet effect
    // (no conflict), the footprint agrees (data bytes ≠ metadata).
    let store = quiet_footprint(
        vec![FootprintRegion::LeaseMeta { base: ValueId(1) }],
        vec![lease_region(1, 8, 8)],
    );
    assert!(store.footprint_admits_invalidation());
    assert!(!store.footprint.kills_region(&FootprintRegion::LeaseMeta { base: ValueId(1) }, &|_, _| false));
    // A metadata write: Phase 0 still sees a quiet effect, the footprint
    // is stricter and kills. Stricter is sound; looser never happens.
    let detach = quiet_footprint(vec![], vec![FootprintRegion::LeaseMeta { base: ValueId(1) }]);
    assert!(detach.footprint_admits_invalidation());
    assert!(detach.footprint.kills_region(&FootprintRegion::LeaseMeta { base: ValueId(1) }, &|_, _| false));
}

// ---------------------------------------------------------------------------
// H — the refusal-category delta (corpus-shaped measurement)
// ---------------------------------------------------------------------------

/// One straight-line block of `(inst, op, result)` triples, terminated by
/// a return — the image shape `verify::doradd0`'s fixtures use.
fn image_of(items: &[(InstId, PcOp, Option<ValueId>)]) -> PcssaFunction {
    let mut f = PcssaFunction::new(BlockId(0));
    let mut insts = Vec::new();
    for (i, op, res) in items {
        f.insts.insert(*i, op.clone());
        insts.push(*i);
        if let Some(v) = res {
            f.value_defs.insert(*v, ValueDefinition::Instruction(*i));
        }
    }
    f.blocks.insert(BlockId(0), insts);
    f.terminators.insert(
        BlockId(0),
        jx_ir::ir::pcssa::block::Terminator::Return { value: None },
    );
    f
}

fn quiet_effects(f: &PcssaFunction) -> HashMap<InstId, EffectSummary> {
    f.insts
        .keys()
        .map(|&i| (i, EffectSummary::pure()))
        .collect::<HashMap<_, _>>()
}

/// The corpus's canonical native-admissible shape: a Float64Array map
/// kernel `dst[i] = src[i]` with a witnessed non-alias between the two
/// leases and a proven index.
fn map_kernel() -> (PcssaFunction, HashMap<InstId, EffectSummary>, FactSet, Vec<Fact>) {
    let f = image_of(&[
        (InstId(0), PcOp::TypedArrayKind { arr: ValueId(1), kind: "F64" }, Some(ValueId(9))),
        (InstId(1), PcOp::TypedArrayKind { arr: ValueId(2), kind: "F64" }, Some(ValueId(10))),
        (InstId(2), PcOp::TypedArrayLoad { arr: ValueId(1), idx: ValueId(3) }, Some(ValueId(4))),
        (InstId(3), PcOp::TypedArrayStore { arr: ValueId(2), idx: ValueId(3), val: ValueId(4) }, None),
        (InstId(4), PcOp::TypedArrayLoad { arr: ValueId(2), idx: ValueId(3) }, Some(ValueId(5))),
        (InstId(5), PcOp::TypedArrayStore { arr: ValueId(1), idx: ValueId(3), val: ValueId(5) }, None),
    ]);
    let effects = quiet_effects(&f);
    let established = vec![
        Fact::NonNull(ValueId(1)),
        Fact::NonNull(ValueId(2)),
        Fact::ExactInteger(ValueId(3)),
        Fact::InBounds(ValueId(3), 0, 8),
        Fact::StableBacking(ValueId(1)),
        Fact::StableBacking(ValueId(2)),
        Fact::NoAlias(ValueId(1), ValueId(2)),
    ];
    let mut facts = FactSet::new();
    for fact in &established {
        facts.admit(fact);
    }
    (f, effects, facts, established)
}

/// A JS-array element loop `a[i] = v`: the conservative shape, where an
/// element store *can* grow the backing and therefore still kills
/// `StableBacking`.
fn element_kernel() -> (PcssaFunction, HashMap<InstId, EffectSummary>, FactSet, Vec<Fact>) {
    let f = image_of(&[
        (InstId(0), PcOp::AllocArray { len: ValueId(7) }, Some(ValueId(1))),
        (InstId(1), PcOp::Const { val: PcConst::Int(0) }, Some(ValueId(2))),
        (InstId(2), PcOp::Const { val: PcConst::Int(7) }, Some(ValueId(4))),
        (InstId(3), PcOp::StoreElem { arr: ValueId(1), idx: ValueId(2), val: ValueId(4) }, None),
        (InstId(4), PcOp::LoadElem { arr: ValueId(1), idx: ValueId(2) }, Some(ValueId(5))),
    ]);
    let effects = quiet_effects(&f);
    let established = vec![
        Fact::NonNull(ValueId(1)),
        Fact::ExactInteger(ValueId(2)),
        Fact::InBounds(ValueId(2), 0, 8),
        Fact::StableBacking(ValueId(1)),
    ];
    let mut facts = FactSet::new();
    for fact in &established {
        facts.admit(fact);
    }
    (f, effects, facts, established)
}

/// A property chain over two static keys of one object: distinct keys are
/// distinct slots, so the writes and reads prove disjoint.
fn property_kernel() -> (PcssaFunction, HashMap<InstId, EffectSummary>, FactSet, Vec<Fact>) {
    let f = image_of(&[
        (InstId(0), PcOp::Alloc { size: ValueId(7) }, Some(ValueId(1))),
        (InstId(1), PcOp::Const { val: PcConst::Int(0) }, Some(ValueId(2))),
        (InstId(2), PcOp::Const { val: PcConst::Int(1) }, Some(ValueId(3))),
        (InstId(3), PcOp::GetProp { obj: ValueId(1), key: ValueId(2) }, Some(ValueId(4))),
        (InstId(4), PcOp::SetProp { obj: ValueId(1), key: ValueId(3), val: ValueId(4) }, None),
        (InstId(5), PcOp::Load { addr: ValueId(1), offset: 0 }, Some(ValueId(6))),
        (InstId(6), PcOp::Store { addr: ValueId(1), offset: 8, val: ValueId(6) }, None),
    ]);
    let effects = quiet_effects(&f);
    let established = vec![
        Fact::NonNull(ValueId(1)),
        Fact::OwnDataProperty(ValueId(1), jx_ir::ir::pcssa::effects::PropertyKey::Static(0)),
        Fact::OwnDataProperty(ValueId(1), jx_ir::ir::pcssa::effects::PropertyKey::Static(1)),
    ];
    let mut facts = FactSet::new();
    for fact in &established {
        facts.admit(fact);
    }
    (f, effects, facts, established)
}

/// The corpus-shaped images the delta is measured over. (The bytecode-view
/// → fact-image conversion lives in the driver binary, which this suite
/// does not own; these are the shapes that conversion emits for the
/// corpus's memory-access kernels.)
fn corpus_shapes() -> Vec<(&'static str, PcssaFunction, HashMap<InstId, EffectSummary>, FactSet, Vec<Fact>)> {
    let map = map_kernel();
    let elem = element_kernel();
    let prop = property_kernel();
    vec![
        ("float64-map", map.0, map.1, map.2, map.3),
        ("element-store", elem.0, elem.1, elem.2, elem.3),
        ("property-chain", prop.0, prop.1, prop.2, prop.3),
    ]
}

#[test]
fn the_refusal_delta_drops_fact_kills_without_adding_any() {
    let mut total = jx_ir::ir::pcssa::memory::FootprintRefusalStats::default();
    let mut per_shape = Vec::new();
    for (name, f, effects, facts, established) in corpus_shapes() {
        let table = derive_footprints(&f, &effects, &facts, 7);
        // The producer's table must pass the independent verifier before
        // any consumer may lean on it (F3).
        assert_eq!(
            verify_footprints(&f, &effects, &facts, &table, 7),
            Ok(()),
            "{name}: the derived table must verify"
        );
        let stats = measure_footprint_refusals(&f, &effects, &facts, &table, &established);
        // The soundness invariant: the footprint relation refines the
        // coarse one — it may remove kills, never add them.
        assert_eq!(stats.unsound_pairs, 0, "{name}: no pair may be newly killed");
        assert!(
            stats.footprint_fact_kills <= stats.coarse_fact_kills,
            "{name}: fact kills may only drop"
        );
        assert!(
            stats.footprint_kills <= stats.coarse_kills,
            "{name}: pair kills may only drop"
        );
        per_shape.push((name, stats.clone()));
        total.pairs += stats.pairs;
        total.coarse_kills += stats.coarse_kills;
        total.structural_kills += stats.structural_kills;
        total.footprint_kills += stats.footprint_kills;
        total.sharpened_pairs += stats.sharpened_pairs;
        total.unproven_cross_base_sharpened += stats.unproven_cross_base_sharpened;
        total.coarse_fact_kills += stats.coarse_fact_kills;
        total.footprint_fact_kills += stats.footprint_fact_kills;
        total.fact_kills_removed += stats.fact_kills_removed;
        total.unsound_pairs += stats.unsound_pairs;
        total.unknown_footprints += stats.unknown_footprints;
        total.known_footprints += stats.known_footprints;
    }
    for (name, s) in &per_shape {
        eprintln!(
            "doradd1b {name}: pairs={} coarse={} structural={} footprint={} sharpened={} unproven_cross_base={} coarse_fact={} footprint_fact={} fact_kills_removed={} unknown_fp={} known_fp={}",
            s.pairs, s.coarse_kills, s.structural_kills, s.footprint_kills,
            s.sharpened_pairs, s.unproven_cross_base_sharpened, s.coarse_fact_kills,
            s.footprint_fact_kills, s.fact_kills_removed, s.unknown_footprints, s.known_footprints
        );
    }
    // The admission win, measured: `StableBacking`/`NoAlias` fact-kills the
    // coarse location rule charged and the footprint relation discharges.
    assert!(
        total.fact_kills_removed > 0,
        "the footprint relation must keep StableBacking/NoAlias facts alive"
    );
    // The `UnprovenNonAlias` refusal category: pairs the fact-blind
    // structural relation refuses and the verified footprints discharge.
    assert!(
        total.unproven_cross_base_sharpened > 0,
        "cross-base pairs with no witness visible to the structural relation must be discharged"
    );
    assert_eq!(total.unsound_pairs, 0);
}

#[test]
fn an_element_store_still_kills_stable_backing_under_the_footprint_rule() {
    // The conservative half of the rule, measured: a JS-array element
    // store writes the element interval *and* the lease metadata (it can
    // grow the backing), so `StableBacking` dies — the footprint relation
    // is not a blanket pardon.
    let (f, effects, facts, established) = element_kernel();
    let table = derive_footprints(&f, &effects, &facts, 7);
    assert_eq!(verify_footprints(&f, &effects, &facts, &table, 7), Ok(()));
    let store = table.get(InstId(3)).expect("the element store's footprint");
    assert!(store.writes.iter().any(|w| matches!(
        w,
        FootprintRegion::Elems { base, .. } if *base == ValueId(1)
    )));
    assert!(store.writes.iter().any(|w| matches!(
        w,
        FootprintRegion::LeaseMeta { base } if *base == ValueId(1)
    )));
    let stats = measure_footprint_refusals(&f, &effects, &facts, &table, &established);
    // The store's write reaches the load's read: a real dependence, kept.
    assert!(stats.footprint_kills > 0, "the element dependence must survive");
    assert_eq!(stats.unsound_pairs, 0);
    // And the fact-kill on StableBacking is *not* discharged here.
    assert!(stats.coarse_fact_kills > 0);
    assert!(stats.footprint_fact_kills > 0);
}

#[test]
fn a_typed_array_data_write_is_the_one_the_footprint_rule_discharges() {
    // The precise contrast: in the map kernel the store's write is the
    // lease's data bytes only, so the same fact-kill the element kernel
    // keeps is discharged here.
    let (f, effects, facts, established) = map_kernel();
    let table = derive_footprints(&f, &effects, &facts, 7);
    let store = table.get(InstId(3)).expect("the map store's footprint");
    assert_eq!(store.writes.len(), 1, "a typed-array store writes one interval");
    assert!(store.writes.iter().any(|w| matches!(
        w,
        FootprintRegion::Lease(i) if i.base == ValueId(2) && i.start == 0 && i.end == 64
    )));
    assert!(!store.writes.iter().any(|w| matches!(
        w,
        FootprintRegion::LeaseMeta { .. }
    )));
    let stats = measure_footprint_refusals(&f, &effects, &facts, &table, &established);
    assert!(stats.fact_kills_removed > 0, "StableBacking/NoAlias survivors");
    assert_eq!(stats.unsound_pairs, 0);
}

// ---------------------------------------------------------------------------
// section I — Phase 1b: the verified table in the SPP schedule gate
//
// Phase 1a made the footprint declarative. Phase 1b lets the schedule gate
// *lean* on it, and what that buys is exactly one thing: a reorder the
// coarse location rule refuses is admitted when both instructions carry
// verified footprints that prove the write set disjoint from the read set.
//
// Every other clause stays where it was. The effect clauses (GC,
// observable, throw, atomics) are re-checked independently, because the
// footprint relation speaks only about memory regions. An uncomputed
// footprint proves nothing. And a table that fails independent
// re-derivation discards the whole transform — fail closed, the coarse
// relation then stands.
//
// The shape under test is the DORADD admission itself: a store through one
// array and a load through a *different* one. The coarse model answers
// "may alias" for two distinct bases because it cannot see the `NoAlias`
// witness; the footprint relation can.
// ---------------------------------------------------------------------------

const I_SRC: ValueId = ValueId(4);
const I_DST: ValueId = ValueId(5);
const I_AUX: ValueId = ValueId(6);
const I_IV: ValueId = ValueId(9);
const I_CMP: InstId = InstId(8);
const I_LOAD: InstId = InstId(9);
const I_MUL: InstId = InstId(10);
const I_STORE: InstId = InstId(11);
const I_NEXT: InstId = InstId(12);
const I_AUX_LOAD: InstId = InstId(14);
const I_HEADER: BlockId = BlockId(1);
const I_BODY: BlockId = BlockId(2);
/// The world epoch every table in this section is stamped and checked at.
const I_EPOCH: u64 = 7;

/// `dst[i] = src[i] * 2`, plus a load of a third, non-aliasing array whose
/// position in the body the schedule is free to move across the store.
///
/// Body order is `LOAD, MUL, STORE, AUX_LOAD, NEXT`; the φ registry is
/// populated because the write-index certificate and the SSA-respect clause
/// both read it.
fn i_loop() -> PcssaFunction {
    let mut f = PcssaFunction::new(BlockId(0));
    f.blocks.insert(
        BlockId(0),
        vec![
            InstId(0),
            InstId(1),
            InstId(2),
            InstId(3),
            InstId(4),
            InstId(5),
            InstId(6),
            InstId(7),
            InstId(15),
        ],
    );
    f.insts.insert(InstId(0), PcOp::Const { val: PcConst::Int(0) }); // v1: i = 0
    f.insts.insert(InstId(1), PcOp::Const { val: PcConst::Int(8) }); // v2: n
    f.insts.insert(InstId(2), PcOp::Const { val: PcConst::Float(2.0) }); // v3
    f.insts.insert(InstId(3), PcOp::AllocArray { len: ValueId(2) }); // v4: src
    f.insts.insert(InstId(4), PcOp::AllocArray { len: ValueId(2) }); // v5: dst
    f.insts.insert(InstId(5), PcOp::AllocArray { len: ValueId(2) }); // v6: aux
    f.insts.insert(InstId(6), PcOp::TypedArrayKind { arr: I_SRC, kind: "F64" });
    f.insts.insert(InstId(7), PcOp::TypedArrayKind { arr: I_DST, kind: "F64" });
    // The aux array's element size: without it the producer cannot turn the
    // aux load into a byte interval, and its footprint stays unknown.
    f.insts.insert(InstId(15), PcOp::TypedArrayKind { arr: I_AUX, kind: "F64" });
    f.terminators.insert(BlockId(0), Terminator::Jump { target: I_HEADER });
    for (v, i) in [
        (1u32, 0u32),
        (2, 1),
        (3, 2),
        (4, 3),
        (5, 4),
        (6, 5),
        (7, 6),
        (8, 7),
        (16, 15),
    ] {
        f.value_defs
            .insert(ValueId(v), ValueDefinition::Instruction(InstId(i)));
    }
    f.blocks.insert(I_HEADER, vec![I_CMP]);
    f.insts.insert(I_CMP, PcOp::Lt { a: I_IV, b: ValueId(2) });
    f.value_defs
        .insert(ValueId(10), ValueDefinition::Instruction(I_CMP));
    f.terminators.insert(
        I_HEADER,
        Terminator::CondBranch {
            cond: ValueId(10),
            then: I_BODY,
            r#else: BlockId(3),
        },
    );
    let mut phi = Phi::new(PhiId(0), I_IV, I_HEADER);
    phi.operands.insert(EdgeId(0), ValueId(1));
    phi.operands.insert(EdgeId(1), ValueId(13));
    f.phis.insert(I_HEADER, vec![phi]);
    f.blocks.insert(
        I_BODY,
        vec![I_LOAD, I_MUL, I_STORE, I_AUX_LOAD, I_NEXT],
    );
    f.insts
        .insert(I_LOAD, PcOp::TypedArrayLoad { arr: I_SRC, idx: I_IV }); // v11
    f.insts
        .insert(I_MUL, PcOp::Mul { a: ValueId(11), b: ValueId(3) }); // v12
    f.insts.insert(
        I_STORE,
        PcOp::TypedArrayStore {
            arr: I_DST,
            idx: I_IV,
            val: ValueId(12),
        },
    );
    f.insts
        .insert(I_AUX_LOAD, PcOp::TypedArrayLoad { arr: I_AUX, idx: I_IV }); // v15
    f.insts.insert(I_NEXT, PcOp::Add { a: I_IV, b: ValueId(3) }); // v13
    for (v, i) in [
        (11u32, I_LOAD.0),
        (12, I_MUL.0),
        (13, I_NEXT.0),
        (15, I_AUX_LOAD.0),
    ] {
        f.value_defs
            .insert(ValueId(v), ValueDefinition::Instruction(InstId(i)));
    }
    f.terminators
        .insert(I_BODY, Terminator::Jump { target: I_HEADER });
    f.blocks.insert(BlockId(3), vec![InstId(13)]);
    f.insts.insert(InstId(13), PcOp::Return { val: None });
    f.terminators
        .insert(BlockId(3), Terminator::Return { value: None });
    f
}

/// The same loop with one extra body instruction (a second store, or a call)
/// spliced in after `MUL`.
fn i_loop_with(extra: PcOp) -> PcssaFunction {
    let mut f = i_loop();
    f.insts.insert(InstId(16), extra);
    let body = f.blocks.get_mut(&I_BODY).expect("the body block");
    let at = body.iter().position(|&i| i == I_STORE).expect("the store");
    body.insert(at, InstId(16));
    f
}

/// The proofs JX-IR established: the accesses are proven, so the typed-array
/// ops refine to plain non-throwing memory ops, and the three distinct
/// allocations are witnessed non-aliasing.
fn i_facts() -> HashMap<GrammarFactId, Fact> {
    let mut m = HashMap::new();
    m.insert(GrammarFactId(1), Fact::NonNull(I_SRC));
    m.insert(GrammarFactId(2), Fact::NonNull(I_DST));
    m.insert(GrammarFactId(3), Fact::NonNull(I_AUX));
    m.insert(GrammarFactId(4), Fact::ExactInteger(I_IV));
    m.insert(GrammarFactId(5), Fact::IntRange(I_IV, 0, 7));
    m.insert(GrammarFactId(6), Fact::InBounds(I_IV, 0, 8));
    m.insert(GrammarFactId(7), Fact::NoAlias(I_DST, I_AUX));
    m
}

/// The request for the loop: the complete access inventory (a load of `src`,
/// a store to `dst`, a load of `aux`), both buffers non-detachable, and the
/// established facts registered as wire IDs.
fn i_request(effects: Vec<(InstId, EffectClass)>) -> SPPRequest {
    SPPRequest {
        world_id: WorldId(1),
        loop_id: LoopId(1),
        header: I_HEADER,
        domain: vec![(I_IV, RangeProof { lo: 0, hi: 7 })],
        induction_vars: vec![AffineRelation {
            var: I_IV,
            stride: 1,
            base: 0,
        }],
        accesses: vec![
            MemoryAccess {
                buffer: BufferId(0),
                array: I_SRC,
                index: I_IV,
                write: false,
            },
            MemoryAccess {
                buffer: BufferId(1),
                array: I_DST,
                index: I_IV,
                write: true,
            },
            MemoryAccess {
                buffer: BufferId(2),
                array: I_AUX,
                index: I_IV,
                write: false,
            },
        ],
        alias_classes: vec![],
        effects,
        types: vec![
            (I_SRC, TypeTag::F64),
            (I_DST, TypeTag::F64),
            (I_AUX, TypeTag::F64),
        ],
        buffers: vec![
            BufferDesc {
                id: BufferId(0),
                elem: TypeTag::F64,
                len: Some(8),
                detachable: false,
            },
            BufferDesc {
                id: BufferId(1),
                elem: TypeTag::F64,
                len: Some(8),
                detachable: false,
            },
            BufferDesc {
                id: BufferId(2),
                elem: TypeTag::F64,
                len: Some(8),
                detachable: false,
            },
        ],
        numeric_contract: NumericContract {
            strict_fp: true,
            no_reassoc: true,
            no_fma_contraction: true,
        },
        cpu_caps: CpuCaps {
            avx2: true,
            avx512: false,
            neon: false,
        },
        budgets: Budgets {
            max_code_size: 4096,
            max_compile_ms: 100,
            max_unroll: 4,
        },
        established_facts: vec![
            FactId(1),
            FactId(2),
            FactId(3),
            FactId(4),
            FactId(5),
            FactId(6),
            FactId(7),
        ],
        profile_hints: BTreeMap::new(),
    }
}

/// A schedule-only accepted result: the schedule gate is what is under test,
/// so no vectorization plan and no relations are claimed.
fn i_schedule(order: Vec<InstId>) -> SPPResult {
    SPPResult {
        transform: TransformId(1),
        accepted: true,
        schedule: Some(Schedule { order }),
        vectorization: None,
        unroll_tile: None,
        parallel: None,
        transformed_relations: vec![],
        required_facts: vec![],
        witnesses: vec![],
        metadata: BTreeMap::new(),
        rejection_reasons: vec![],
    }
}

/// The producer bundle for the loop, derived exactly as the pipeline's SPP
/// stage derives it: the refined effect table and the admissible fact set,
/// fed to the footprint producer at the world epoch.
fn i_table(
    f: &PcssaFunction,
    req: &SPPRequest,
    facts: &HashMap<GrammarFactId, Fact>,
) -> FootprintTable {
    let (refined, set) = jx_ir::verify::spp::footprint_producer_inputs(f, req, facts);
    derive_footprints(f, &refined, &set, I_EPOCH)
}

fn i_known() -> HashSet<TransformId> {
    HashSet::from([TransformId(1)])
}

/// The identity schedule: `CMP, LOAD, MUL, STORE, AUX_LOAD, NEXT`.
const I_IDENTITY: [InstId; 6] = [I_CMP, I_LOAD, I_MUL, I_STORE, I_AUX_LOAD, I_NEXT];

#[test]
fn a_proved_disjoint_pair_is_reordered_under_the_verified_table() {
    let f = i_loop();
    let req = i_request(vec![
        (I_LOAD, EffectClass::Read),
        (I_MUL, EffectClass::Pure),
        (I_STORE, EffectClass::Write),
        (I_AUX_LOAD, EffectClass::Read),
        (I_NEXT, EffectClass::Pure),
        (I_CMP, EffectClass::Pure),
    ]);
    let facts = i_facts();
    // Control: the identity schedule is admitted either way.
    assert_eq!(
        jx_ir::verify::spp::verify_spp_result(
            &f,
            &req,
            &i_schedule(I_IDENTITY.to_vec()),
            &facts,
            &[I_HEADER, I_BODY],
            &i_known(),
        ),
        Ok(())
    );
    // The reorder: `AUX_LOAD` moves ahead of the store to `dst`.
    let moved = i_schedule(vec![I_CMP, I_LOAD, I_AUX_LOAD, I_MUL, I_STORE, I_NEXT]);
    // Without a table the coarse location rule refuses it: two distinct
    // bases may alias, and the coarse model cannot see the witness.
    let err = jx_ir::verify::spp::verify_spp_result(
        &f,
        &req,
        &moved,
        &facts,
        &[I_HEADER, I_BODY],
        &i_known(),
    )
    .expect_err("the coarse rule must refuse two distinct bases");
    assert!(
        matches!(
            err,
            SppVerifyError::UnsafeReorder {
                before: I_AUX_LOAD,
                after: I_STORE
            }
        ),
        "the refused pair is the aux load and the dst store, got {err:?}"
    );
    // With the verified table the same reorder is admitted: the store's
    // write interval and the load's read interval are proved disjoint.
    let table = i_table(&f, &req, &facts);
    let (refined, set) = jx_ir::verify::spp::footprint_producer_inputs(&f, &req, &facts);
    assert_eq!(
        verify_footprints(&f, &refined, &set, &table, I_EPOCH),
        Ok(()),
        "the derived table must verify before it may be leaned on"
    );
    assert_eq!(
        jx_ir::verify::spp::verify_spp_result_with_footprints(
            &f,
            &req,
            &moved,
            &facts,
            &[I_HEADER, I_BODY],
            &i_known(),
            &table,
            I_EPOCH,
        ),
        Ok(()),
        "the verified footprint table discharges the reorder"
    );
}

#[test]
fn a_throwing_effect_is_never_relaxed_by_a_footprint() {
    // The footprint relation speaks only about memory regions, so the effect
    // clauses are re-checked independently. A call in the body keeps its
    // may-throw effect no matter what a table claims about its regions.
    let f = i_loop_with(PcOp::Call {
        callee: ValueId(20),
        args: vec![ValueId(11)],
    });
    let req = i_request(vec![
        (I_LOAD, EffectClass::Read),
        (I_MUL, EffectClass::Pure),
        (I_STORE, EffectClass::Write),
        (I_AUX_LOAD, EffectClass::Read),
        (I_NEXT, EffectClass::Pure),
        (I_CMP, EffectClass::Pure),
    ]);
    let facts = i_facts();
    // A table that *claims* a known footprint for the call — the forgery the
    // effect clause exists to stop, handed straight to the schedule gate.
    let mut table = i_table(&f, &req, &facts);
    table.insert(
        InstId(16),
        Footprint::known(
            BTreeSet::from([FootprintRegion::Lease(LeaseInterval {
                base: I_AUX,
                start: 0,
                end: 8,
            })]),
            BTreeSet::new(),
            I_EPOCH,
        ),
    );
    let moved = i_schedule(vec![I_CMP, I_LOAD, I_MUL, I_STORE, InstId(16), I_AUX_LOAD, I_NEXT]);
    let err = jx_ir::verify::spp::verify_spp_transform(&jx_ir::verify::spp::SppVerifyCtx {
        func: &f,
        request: &req,
        result: &moved,
        established: &facts,
        region_blocks: &[I_HEADER, I_BODY],
        known_transforms: &i_known(),
        footprints: Some(&table),
    })
    .expect_err("a may-throw effect is never relaxed by a footprint");
    assert!(
        matches!(err, SppVerifyError::UnsafeReorder { before: I_STORE, after: InstId(16) }),
        "the call must not commute with the store, got {err:?}"
    );
}

#[test]
fn an_uncomputed_footprint_proves_nothing() {
    // An absent or unknown entry is not evidence: the pair falls back to the
    // coarse relation, which refuses it.
    let f = i_loop();
    let req = i_request(vec![
        (I_LOAD, EffectClass::Read),
        (I_MUL, EffectClass::Pure),
        (I_STORE, EffectClass::Write),
        (I_AUX_LOAD, EffectClass::Read),
        (I_NEXT, EffectClass::Pure),
        (I_CMP, EffectClass::Pure),
    ]);
    let facts = i_facts();
    let mut table = i_table(&f, &req, &facts);
    table.insert(I_STORE, Footprint::unknown());
    let moved = i_schedule(vec![I_CMP, I_LOAD, I_AUX_LOAD, I_MUL, I_STORE, I_NEXT]);
    let err = jx_ir::verify::spp::verify_spp_transform(&jx_ir::verify::spp::SppVerifyCtx {
        func: &f,
        request: &req,
        result: &moved,
        established: &facts,
        region_blocks: &[I_HEADER, I_BODY],
        known_transforms: &i_known(),
        footprints: Some(&table),
    })
    .expect_err("an unknown footprint proves nothing");
    assert!(
        matches!(
            err,
            SppVerifyError::UnsafeReorder {
                before: I_AUX_LOAD,
                after: I_STORE
            }
        ),
        "the pair falls back to the coarse relation, got {err:?}"
    );
}

#[test]
fn a_forged_footprint_table_discards_the_whole_transform() {
    // A table that narrows a region the rules do not prove fails independent
    // re-derivation, and the transform is discarded — the coarse relation
    // stands, and nothing is admitted.
    let f = i_loop();
    let req = i_request(vec![
        (I_LOAD, EffectClass::Read),
        (I_MUL, EffectClass::Pure),
        (I_STORE, EffectClass::Write),
        (I_AUX_LOAD, EffectClass::Read),
        (I_NEXT, EffectClass::Pure),
        (I_CMP, EffectClass::Pure),
    ]);
    let facts = i_facts();
    let mut table = i_table(&f, &req, &facts);
    table.insert(
        I_STORE,
        Footprint::known(
            BTreeSet::from([FootprintRegion::Lease(LeaseInterval {
                base: I_DST,
                start: 0,
                end: 8, // half the interval the rules prove
            })]),
            BTreeSet::from([FootprintRegion::LeaseMeta { base: I_DST }]),
            I_EPOCH,
        ),
    );
    let moved = i_schedule(vec![I_CMP, I_LOAD, I_AUX_LOAD, I_MUL, I_STORE, I_NEXT]);
    let err = jx_ir::verify::spp::verify_spp_result_with_footprints(
        &f,
        &req,
        &moved,
        &facts,
        &[I_HEADER, I_BODY],
        &i_known(),
        &table,
        I_EPOCH,
    )
    .expect_err("a narrowed region is a forged claim");
    assert!(
        matches!(err, SppVerifyError::UnverifiedFootprint(_)),
        "the transform is discarded, not admitted on a forged table, got {err:?}"
    );
}

#[test]
fn a_stale_epoch_discards_the_whole_transform() {
    // A footprint is only meaningful against the world it was computed in.
    let f = i_loop();
    let req = i_request(vec![
        (I_LOAD, EffectClass::Read),
        (I_MUL, EffectClass::Pure),
        (I_STORE, EffectClass::Write),
        (I_AUX_LOAD, EffectClass::Read),
        (I_NEXT, EffectClass::Pure),
        (I_CMP, EffectClass::Pure),
    ]);
    let facts = i_facts();
    let table = i_table(&f, &req, &facts);
    let moved = i_schedule(vec![I_CMP, I_LOAD, I_AUX_LOAD, I_MUL, I_STORE, I_NEXT]);
    let err = jx_ir::verify::spp::verify_spp_result_with_footprints(
        &f,
        &req,
        &moved,
        &facts,
        &[I_HEADER, I_BODY],
        &i_known(),
        &table,
        I_EPOCH + 1,
    )
    .expect_err("a stale stamp is refused");
    assert!(
        matches!(err, SppVerifyError::UnverifiedFootprint(_)),
        "the transform is discarded, got {err:?}"
    );
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// The offset of the single occurrence of `needle` in `haystack`.
fn find_unique(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let mut found = None;
    for (i, w) in haystack.windows(needle.len()).enumerate() {
        if w == needle {
            if found.is_some() {
                return None; // not unique
            }
            found = Some(i);
        }
    }
    found
}

/// The sentinel instruction id the summary-level structural check uses
/// (the summary level has no instruction).
#[allow(dead_code)]
fn summary_level_inst() -> InstId {
    InstId(0)
}