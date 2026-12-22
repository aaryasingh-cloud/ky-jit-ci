//! SPP Layer 1 — Non-Affine Dependence (Gray Zone)
//!
//! Range-based runtime disambiguation for non-affine accesses.
//! Handles array-of-structs, indirect indexing (A[B[i]]), pointer chasing.
//!
//! This is the "middle tier" between full affine analysis and full speculation.
//!
//! # What is never claimed
//!
//! A non-affine access is **never** reported as [`DependenceType::None`]. The
//! two answers this module gives are:
//! - [`DependenceType::RuntimeCheckable`] when the access's index has a
//!   provable bounded range — a `RangeExpr` (`A[i % C]`, `A[min(i,K)]`,
//!   `A[max(i,K)]`) or an affine indirection (`A[B[i]]`) — with the real
//!   bounds as the check;
//! - [`DependenceType::MayDepend`] otherwise, with a description of the
//!   disambiguation a backend would have to perform.
//!
//! Proving *absence* is the certificate's job: a range that misses its
//! partner's is recorded as a structured [`NonAffinePairFact::disjoint`] fact,
//! but the dependence itself stays checkable rather than `None`.
//!
//! # Structured facts
//!
//! Alongside the dependences, the analyzer classifies every non-affine access
//! into a [`NonAffinePattern`] (periodic, clamped, indirect, or opaque) with
//! its provable bounds — [`NonAffineFact`], and per pair
//! [`NonAffinePairFact`]. Those are the machine-readable form the dependences
//! are derived from, for consumers that need more than a prose description.
//!
//! Only same-base pairs are reported: two accesses of differently named arrays
//! are different arrays (UDDP base-name semantics) and have nothing to
//! disambiguate.

use crate::layer1::types::{DependenceType, NonAffineDependence, RuntimeTest};
use m0::ir::{Access, IndexKind, Loop, OffsetValue, RangeExpr};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// A non-affine access descriptor
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NonAffineAccess {
    pub access_idx: usize,
    pub base: String,
    pub index_kind: NonAffineIndexKind,
    pub elem_size: i64,
    /// The constant part of the access offset. A parametric offset has no
    /// constant part and is recorded as 0 — the range computation is the
    /// authority, and it refuses to be exact when the offset is parametric.
    pub offset: i64,
}

/// Kinds of non-affine index expressions we can handle
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum NonAffineIndexKind {
    /// Indirect indexing: A[B[i]] where B is known
    Indirect {
        indirect_base: String,
        indirect_index: Vec<i64>,
        indirect_offset: i64,
    },
    /// Modulo indexing: A[i % C]
    Modulo {
        iv: usize,
        modulus: i64,
    },
    /// Min/Max clamping: A[min(i, K)] or A[max(i, K)]
    Clamp {
        iv: usize,
        bound: i64,
        is_min: bool,
    },
    /// Symbolic range: index in [lo_expr, hi_expr]
    SymbolicRange {
        lo: String,
        hi: String,
    },
    /// Pointer chase: A[ptr] where ptr follows a known chain
    PointerChase {
        chain_var: String,
        table: Vec<i64>,
        init: i64,
        max_steps: usize,
    },
}

impl NonAffineIndexKind {
    /// The structured pattern this kind denotes.
    fn pattern(&self) -> NonAffinePattern {
        match self {
            NonAffineIndexKind::Indirect {
                indirect_base,
                indirect_index,
                ..
            } => NonAffinePattern::Indirect {
                indirect_base: indirect_base.clone(),
                // The indirection's stride. 0 when no coefficient is present,
                // which the range computation already reads as "no bound".
                stride: indirect_index.first().copied().unwrap_or(0),
            },
            NonAffineIndexKind::Modulo { iv, modulus } => NonAffinePattern::Periodic {
                iv: *iv,
                period: *modulus,
            },
            NonAffineIndexKind::Clamp { iv, bound, is_min } => NonAffinePattern::Clamped {
                iv: *iv,
                bound: *bound,
                is_min: *is_min,
            },
            NonAffineIndexKind::SymbolicRange { lo, hi } => NonAffinePattern::Opaque {
                description: format!("range [{}, {}]", lo, hi),
            },
            NonAffineIndexKind::PointerChase {
                chain_var,
                max_steps,
                ..
            } => NonAffinePattern::Opaque {
                description: format!("pointer chase via {} (<= {} steps)", chain_var, max_steps),
            },
        }
    }
}

/// A non-affine index pattern this build recognizes by name.
///
/// A pattern is *survivable* when its bounds are provable: dependence analysis
/// can then emit a range guard instead of treating the access as unknown.
/// [`NonAffinePattern::Opaque`] is the honest fallback for every shape with no
/// static structure here.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum NonAffinePattern {
    /// `A[i % C]` — periodic: the touched set is exactly `{0, …, C-1}`, so two
    /// accesses with the same period can only collide inside one period.
    Periodic { iv: usize, period: i64 },
    /// `A[min(i, K)]` / `A[max(i, K)]` — clamped into a bounded interval.
    Clamped { iv: usize, bound: i64, is_min: bool },
    /// `A[B[i]]` — indirect through a base whose index domain is known.
    Indirect { indirect_base: String, stride: i64 },
    /// A shape with no static structure this build can name (a surface
    /// expression, a hash or product index, a symbolic fixed point, …).
    Opaque { description: String },
}

/// A structured classification of one non-affine access: the pattern its index
/// follows and, when that pattern's bounds are provable, the exact element
/// range it can touch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NonAffineFact {
    /// Index of the access in `Loop::body`.
    pub access: usize,
    pub base: String,
    pub pattern: NonAffinePattern,
    /// The exact element range, when the pattern's bounds are provable.
    /// `None` when they are not — never a guessed bound.
    pub range: Option<IndexRange>,
}

/// Range of possible indices for an access
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexRange {
    pub lo: i64,
    pub hi: i64,
    pub stride: i64,
    pub is_exact: bool,
}

impl IndexRange {
    /// The range used when nothing better is known: unbounded and inexact.
    pub fn unknown() -> Self {
        IndexRange {
            lo: i64::MIN / 2,
            hi: i64::MAX / 2,
            stride: 1,
            is_exact: false,
        }
    }

    /// Do these two ranges provably miss each other?
    pub fn disjoint(&self, other: &IndexRange) -> bool {
        self.is_exact && other.is_exact && (self.hi < other.lo || other.hi < self.lo)
    }
}

/// Non-affine dependence analyzer.
pub struct NonAffineAnalyzer {
    loop_: Loop,
    non_affine_accesses: Vec<NonAffineAccess>,
    range_cache: HashMap<usize, IndexRange>,
    fact_cache: Vec<NonAffineFact>,
}

impl NonAffineAnalyzer {
    pub fn new(loop_: &Loop) -> Self {
        let mut non_affine_accesses = Vec::new();
        for (idx, access) in loop_.body.iter().enumerate() {
            if let Some(index_kind) = classify_non_affine(access) {
                non_affine_accesses.push(NonAffineAccess {
                    access_idx: idx,
                    base: access.base.clone(),
                    index_kind,
                    elem_size: access.elem_size,
                    offset: access.offset.as_const().unwrap_or(0),
                });
            }
        }
        let mut range_cache = HashMap::new();
        for na in &non_affine_accesses {
            let range = compute_index_range(loop_, na.access_idx);
            range_cache.insert(na.access_idx, range);
        }
        let fact_cache = non_affine_accesses
            .iter()
            .map(|na| NonAffineFact {
                access: na.access_idx,
                base: na.base.clone(),
                pattern: na.index_kind.pattern(),
                // The exact range, when the pattern's bounds are provable.
                range: range_cache.get(&na.access_idx).filter(|r| r.is_exact).cloned(),
            })
            .collect();
        Self {
            loop_: loop_.clone(),
            non_affine_accesses,
            range_cache,
            fact_cache,
        }
    }

    /// The non-affine accesses found in the loop.
    pub fn non_affine_accesses(&self) -> &[NonAffineAccess] {
        &self.non_affine_accesses
    }

    /// The structured classification of access `idx`, if it is non-affine.
    pub fn fact(&self, access_idx: usize) -> Option<&NonAffineFact> {
        self.fact_cache.iter().find(|f| f.access == access_idx)
    }

    /// Every structured non-affine classification, in access order.
    pub fn facts(&self) -> &[NonAffineFact] {
        &self.fact_cache
    }

    /// The structured pair fact for two same-base accesses. The caller has
    /// already established that at least one side is non-affine and that both
    /// sides name the same base.
    pub fn pair_fact(&self, p: usize, q: usize) -> NonAffinePairFact {
        let src_fact = self.fact(p);
        let dst_fact = self.fact(q);
        let src_range = src_fact.as_ref().and_then(|f| f.range.clone());
        let dst_range = dst_fact.as_ref().and_then(|f| f.range.clone());
        let disjoint = match (&src_range, &dst_range) {
            (Some(a), Some(b)) if a.is_exact && b.is_exact => {
                if a.disjoint(b) {
                    DisjointResult::Disjoint
                } else {
                    DisjointResult::Overlapping
                }
            }
            _ => DisjointResult::Unknown,
        };
        // The sharper side's pattern: the one that carries provable bounds,
        // with the source winning a tie (and standing in when only it is
        // non-affine).
        let exact = |f: &NonAffineFact| f.range.as_ref().is_some_and(|r| r.is_exact);
        let pattern = match (src_fact, dst_fact) {
            (Some(s), Some(d)) => {
                if exact(s) || !exact(d) {
                    s.pattern.clone()
                } else {
                    d.pattern.clone()
                }
            }
            (Some(s), None) => s.pattern.clone(),
            (None, d) => d
                .expect("a pair fact is only built when a side is non-affine")
                .pattern
                .clone(),
        };
        let base = self.loop_.body[p].base.clone();
        let checks = pair_checks(&base, src_fact, dst_fact, &src_range, &dst_range);
        NonAffinePairFact {
            src: p,
            dst: q,
            base,
            pattern,
            src_range,
            dst_range,
            disjoint,
            checks,
        }
    }

    /// Is access `idx` non-affine?
    pub fn is_non_affine(&self, idx: usize) -> bool {
        self.range_cache.contains_key(&idx)
            || self
                .non_affine_accesses
                .iter()
                .any(|a| a.access_idx == idx)
    }

    /// Compute the index range for a non-affine access.
    pub fn compute_range(&mut self, access_idx: usize) -> IndexRange {
        self.range_cache
            .get(&access_idx)
            .cloned()
            .unwrap_or_else(|| compute_index_range(&self.loop_, access_idx))
    }

    /// Check if two non-affine accesses are provably disjoint.
    pub fn check_disjoint(&mut self, p: usize, q: usize) -> DisjointResult {
        let rp = self.compute_range(p);
        let rq = self.compute_range(q);
        if rp.disjoint(&rq) {
            DisjointResult::Disjoint
        } else if rp.is_exact && rq.is_exact {
            DisjointResult::Overlapping
        } else {
            DisjointResult::Unknown
        }
    }

    /// Generate a runtime check for a dependence that couldn't be proven disjoint.
    pub fn generate_runtime_check(&mut self, p: usize, q: usize) -> Option<RuntimeCheck> {
        let rp = self.compute_range(p);
        let rq = self.compute_range(q);
        // The check is only emitable when at least one side has a real range:
        // a guard over an unknown range would be a guess.
        let range = if rp.is_exact { Some(rp) } else { rq.is_exact.then_some(rq) };
        let base = self
            .loop_
            .body
            .get(p)
            .or_else(|| self.loop_.body.get(q))
            .map(|a| a.base.clone())?;
        range.map(|r| RuntimeCheck::RangeCheck {
            base,
            lo: r.lo,
            hi: r.hi,
        })
    }
}

/// Result of disjointness check
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DisjointResult {
    Disjoint,
    Overlapping,
    Unknown,
}

/// A structured, pair-level non-affine fact: what can be said about one
/// same-base non-affine access pair without guessing.
///
/// This is the machine-readable form of the dependence the analyzer reports:
/// the surviving pattern, both sides' provable bounds, what those bounds prove
/// about each other, and the runtime checks that would license speculating.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NonAffinePairFact {
    pub src: usize,
    pub dst: usize,
    pub base: String,
    /// The sharper of the two sides' patterns — the one that carries provable
    /// bounds when only one side does.
    pub pattern: NonAffinePattern,
    /// Each side's exact element range, when provable.
    pub src_range: Option<IndexRange>,
    pub dst_range: Option<IndexRange>,
    /// What the two ranges prove about each other.
    pub disjoint: DisjointResult,
    /// The runtime checks that license speculative parallelization, cheapest
    /// first. Empty when no check can be honestly emitted.
    pub checks: Vec<RuntimeTest>,
}

/// Runtime check specification
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RuntimeCheck {
    RangeCheck {
        base: String,
        lo: i64,
        hi: i64,
    },
    VersionCheck {
        base: String,
        version: u64,
    },
    PointerEquality {
        base1: String,
        base2: String,
    },
    ModuloCheck {
        base: String,
        modulus: i64,
    },
}

impl RuntimeCheck {
    /// The SPP-layer form of this check.
    pub fn to_runtime_test(&self) -> RuntimeTest {
        match self {
            RuntimeCheck::RangeCheck { base, lo, hi } => RuntimeTest::RangeCheck {
                base: base.clone(),
                lo: *lo,
                hi: *hi,
            },
            RuntimeCheck::VersionCheck { base, version } => RuntimeTest::VersionCheck {
                base: base.clone(),
                version: *version,
            },
            RuntimeCheck::PointerEquality { base1, base2 } => RuntimeTest::PointerEquality {
                base1: base1.clone(),
                base2: base2.clone(),
            },
            RuntimeCheck::ModuloCheck { base, modulus } => RuntimeTest::ModuloCheck {
                base: base.clone(),
                modulus: *modulus,
            },
        }
    }
}

/// The structured non-affine classifications of a loop's accesses.
pub fn analyze_non_affine_facts(loop_: &Loop) -> Vec<NonAffineFact> {
    NonAffineAnalyzer::new(loop_).facts().to_vec()
}

/// The structured pair facts for a loop's same-base non-affine access pairs.
pub fn analyze_non_affine_pair_facts(loop_: &Loop) -> Vec<NonAffinePairFact> {
    let analyzer = NonAffineAnalyzer::new(loop_);
    let n = loop_.body.len();
    let mut out = Vec::new();

    for p in 0..n {
        for q in 0..n {
            if p == q {
                continue;
            }
            if !analyzer.is_non_affine(p) && !analyzer.is_non_affine(q) {
                continue;
            }
            // Different base names are different arrays: nothing to
            // disambiguate, and nothing to report.
            if loop_.body[p].base != loop_.body[q].base {
                continue;
            }
            out.push(analyzer.pair_fact(p, q));
        }
    }
    out
}

/// Map one structured pair fact onto SPP's dependence vocabulary.
///
/// A provable range on either side licenses a real check; without one the pair
/// is `MayDepend` with the disambiguation a backend would have to perform.
pub fn non_affine_dependence_of(fact: &NonAffinePairFact) -> NonAffineDependence {
    let ranged = fact
        .src_range
        .as_ref()
        .or(fact.dst_range.as_ref())
        .filter(|r| r.is_exact);
    let (dep_type, runtime_check) = match ranged {
        Some(range) => (
            DependenceType::RuntimeCheckable {
                test: RuntimeCheck::RangeCheck {
                    base: fact.base.clone(),
                    lo: range.lo,
                    hi: range.hi,
                }
                .to_runtime_test(),
            },
            format!(
                "range check: {}[{}..{}] ({}) must be disjoint from the partner access's range, else run the serial version",
                fact.base, range.lo, range.hi, describe_pattern(&fact.pattern)
            ),
        ),
        None => (
            DependenceType::MayDepend,
            format!(
                "non-affine index on base {} ({}): no static range; runtime disambiguation required",
                fact.base,
                describe_pattern(&fact.pattern)
            ),
        ),
    };
    NonAffineDependence {
        src: fact.src,
        dst: fact.dst,
        dep_type,
        runtime_check: Some(runtime_check),
    }
}

/// Analyze non-affine dependences for a loop.
///
/// Every reported pair is a [`NonAffinePairFact`] mapped by
/// [`non_affine_dependence_of`]. The bounds come from the analyzer's own range
/// computation, so an affine indirection (`A[B[i]]`) is bounded exactly like a
/// `RangeExpr` rather than degrading to "no static range".
pub fn analyze_non_affine_dependences(loop_: &Loop) -> Vec<NonAffineDependence> {
    analyze_non_affine_pair_facts(loop_)
        .iter()
        .map(non_affine_dependence_of)
        .collect()
}

/// The prose form of a pattern, for a dependence's `runtime_check`
/// description.
fn describe_pattern(pattern: &NonAffinePattern) -> String {
    match pattern {
        NonAffinePattern::Periodic { period, .. } => format!("modulo {}", period),
        NonAffinePattern::Clamped { bound, is_min, .. } => {
            format!("{} clamp at {}", if *is_min { "min" } else { "max" }, bound)
        }
        NonAffinePattern::Indirect { indirect_base, .. } => {
            format!("indirect through {}", indirect_base)
        }
        NonAffinePattern::Opaque { description } => description.clone(),
    }
}

/// The runtime checks a pair fact licenses, cheapest first.
///
/// A periodic pair whose two sides share one period gets the modulo check
/// first: `i % C == j % C` is then the exact collision condition, and it is
/// cheaper to test than a range. Every provable range adds a range guard.
fn pair_checks(
    base: &str,
    src_fact: Option<&NonAffineFact>,
    dst_fact: Option<&NonAffineFact>,
    src_range: &Option<IndexRange>,
    dst_range: &Option<IndexRange>,
) -> Vec<RuntimeTest> {
    let mut checks = Vec::new();
    let period_of = |f: Option<&NonAffineFact>| match f.map(|f| &f.pattern) {
        Some(NonAffinePattern::Periodic { period, .. }) => Some(*period),
        _ => None,
    };
    if let (Some(a), Some(b)) = (period_of(src_fact), period_of(dst_fact)) {
        if a == b {
            checks.push(
                RuntimeCheck::ModuloCheck {
                    base: base.to_string(),
                    modulus: a,
                }
                .to_runtime_test(),
            );
        }
    }
    for range in [src_range, dst_range].into_iter().flatten() {
        if range.is_exact {
            let check = RuntimeCheck::RangeCheck {
                base: base.to_string(),
                lo: range.lo,
                hi: range.hi,
            }
            .to_runtime_test();
            // Two sides with the same range need one guard, not two.
            if !checks.contains(&check) {
                checks.push(check);
            }
        }
    }
    checks
}

/// Classify an access as non-affine, if it is one.
fn classify_non_affine(access: &Access) -> Option<NonAffineIndexKind> {
    if let Some(indirect) = &access.indirect {
        return Some(NonAffineIndexKind::Indirect {
            indirect_base: indirect.base.clone(),
            indirect_index: indirect.index.clone(),
            indirect_offset: indirect.offset,
        });
    }
    if let Some(range) = &access.range {
        return Some(match range {
            RangeExpr::Mod { iv, modulus } => NonAffineIndexKind::Modulo {
                iv: *iv,
                modulus: *modulus,
            },
            RangeExpr::ModParam { iv, modulus } => match modulus.as_const() {
                Some(m) => NonAffineIndexKind::Modulo { iv: *iv, modulus: m },
                None => NonAffineIndexKind::SymbolicRange {
                    lo: "0".to_string(),
                    hi: format!("{}-1", modulus.to_string_repr()),
                },
            },
            RangeExpr::Min { iv, cap } => NonAffineIndexKind::Clamp {
                iv: *iv,
                bound: *cap,
                is_min: true,
            },
            RangeExpr::Max { iv, floor } => NonAffineIndexKind::Clamp {
                iv: *iv,
                bound: *floor,
                is_min: false,
            },
        });
    }
    // A surface expression means `index`/`offset` are stale placeholders that
    // only m0's M2g normalization can turn into an affine form. Until then the
    // access has no statically known index, so it is non-affine here too.
    if let Some(expr) = &access.expr {
        return Some(NonAffineIndexKind::SymbolicRange {
            lo: format!("un-normalized `{}`", expr),
            hi: format!("un-normalized `{}`", expr),
        });
    }
    match &access.index_kind {
        IndexKind::Affine => None,
        IndexKind::Range(range) => Some(match range {
            RangeExpr::Mod { iv, modulus } => NonAffineIndexKind::Modulo {
                iv: *iv,
                modulus: *modulus,
            },
            RangeExpr::ModParam { iv, modulus } => match modulus.as_const() {
                Some(m) => NonAffineIndexKind::Modulo { iv: *iv, modulus: m },
                None => NonAffineIndexKind::SymbolicRange {
                    lo: "0".to_string(),
                    hi: format!("{}-1", modulus.to_string_repr()),
                },
            },
            RangeExpr::Min { iv, cap } => NonAffineIndexKind::Clamp {
                iv: *iv,
                bound: *cap,
                is_min: true,
            },
            RangeExpr::Max { iv, floor } => NonAffineIndexKind::Clamp {
                iv: *iv,
                bound: *floor,
                is_min: false,
            },
        }),
        IndexKind::Product(expr) => Some(NonAffineIndexKind::SymbolicRange {
            lo: format!("non-affine product index {:?}", expr),
            hi: format!("non-affine product index {:?}", expr),
        }),
        IndexKind::Hash(h) => Some(NonAffineIndexKind::SymbolicRange {
            lo: format!("hash(i; c={}, shift={}, mask={})", h.c, h.shift, h.mask),
            hi: format!("hash(i; c={}, shift={}, mask={})", h.c, h.shift, h.mask),
        }),
        IndexKind::Recurrence(r) => Some(NonAffineIndexKind::SymbolicRange {
            lo: format!("recurrence(order {})", r.coeffs.len()),
            hi: format!("recurrence(order {})", r.coeffs.len()),
        }),
        IndexKind::FixedPoint(t) => Some(NonAffineIndexKind::SymbolicRange {
            lo: format!("fixed point over a table of {} entries", t.next.len()),
            hi: format!("fixed point over a table of {} entries", t.next.len()),
        }),
        IndexKind::SymbolicFixedPoint { max_steps, .. } => Some(NonAffineIndexKind::SymbolicRange {
            lo: format!("symbolic fixed point (<= {} steps)", max_steps),
            hi: format!("symbolic fixed point (<= {} steps)", max_steps),
        }),
        IndexKind::Polyhedral { dim, .. } => Some(NonAffineIndexKind::SymbolicRange {
            lo: format!("polyhedral index (dim {})", dim),
            hi: format!("polyhedral index (dim {})", dim),
        }),
    }
}

/// The range expression an access carries, in either IR encoding: the
/// [`Access::range`] field, or [`IndexKind::Range`] on the access's index kind
/// (m0's checker reads both, the field first).
fn access_range_expr(access: &Access) -> Option<&RangeExpr> {
    access.range.as_ref().or_else(|| match &access.index_kind {
        IndexKind::Range(range) => Some(range),
        _ => None,
    })
}

/// The element-index range an access can touch, or an inexact unbounded range
/// when the shape gives no bound.
fn compute_index_range(loop_: &Loop, idx: usize) -> IndexRange {
    let Some(access) = loop_.body.get(idx) else {
        return IndexRange::unknown();
    };

    if let Some(range) = access_range_expr(access) {
        return match range {
            RangeExpr::Mod { modulus, .. } if *modulus > 0 => IndexRange {
                lo: 0,
                hi: modulus - 1,
                stride: 1,
                is_exact: true,
            },
            RangeExpr::ModParam { modulus, .. } => match modulus.as_const() {
                Some(m) if m > 0 => IndexRange {
                    lo: 0,
                    hi: m - 1,
                    stride: 1,
                    is_exact: true,
                },
                _ => IndexRange::unknown(),
            },
            RangeExpr::Min { iv, cap } => match iv_bounds(loop_, *iv) {
                Some((lo, hi)) => IndexRange {
                    lo,
                    hi: hi.min(*cap),
                    stride: 1,
                    is_exact: true,
                },
                None => IndexRange::unknown(),
            },
            RangeExpr::Max { iv, floor } => match iv_bounds(loop_, *iv) {
                Some((lo, hi)) => IndexRange {
                    lo: lo.max(*floor),
                    hi,
                    stride: 1,
                    is_exact: true,
                },
                None => IndexRange::unknown(),
            },
            _ => IndexRange::unknown(),
        };
    }

    if let Some(indirect) = &access.indirect {
        // A[B[i] + k] with B[i] = c*i + d over [domain_lo, domain_hi).
        //
        // The affine reading of the indirection is only the whole story for a
        // depth-1 loop: a deeper nest's `indirect.index` carries one
        // coefficient per IV and this computation reads only the first. A
        // parametric outer offset, or a literal table (M2a.5, whose
        // injectivity this build does not prove), likewise breaks it. In each
        // of those cases the range is *inexact* — never a wrong bound.
        let affine_indirection = loop_.depth == 1
            && indirect.table.is_none()
            && matches!(access.offset, OffsetValue::Const(_));
        let c = indirect.index.first().copied().unwrap_or(0);
        if affine_indirection && c != 0 {
            let d = indirect.offset;
            let outer = access.offset.as_const().unwrap_or(0);
            let lo_b = (c as i128) * (indirect.domain_lo as i128) + d as i128;
            let hi_b = (c as i128) * (indirect.domain_hi.saturating_sub(1) as i128) + d as i128;
            let (lo_b, hi_b) = if lo_b <= hi_b { (lo_b, hi_b) } else { (hi_b, lo_b) };
            let lo = lo_b + outer as i128;
            let hi = hi_b + outer as i128;
            if lo <= i64::MAX as i128 && hi >= i64::MIN as i128 {
                return IndexRange {
                    lo: lo as i64,
                    hi: hi as i64,
                    stride: c.unsigned_abs() as i64,
                    is_exact: true,
                };
            }
        }
        return IndexRange::unknown();
    }

    IndexRange::unknown()
}

/// The first and last value IV `k` takes, or `None` when the IV is unknown or
/// its domain is too large to enumerate exactly.
fn iv_bounds(loop_: &Loop, k: usize) -> Option<(i64, i64)> {
    let iv = loop_.ivs.get(k)?;
    if iv.step <= 0 {
        return None;
    }
    let span = (iv.upper as i128) - (iv.lower as i128);
    let step = iv.step as i128;
    if span <= 0 || span > (i64::MAX as i128) {
        return None;
    }
    let trips = (span + step - 1) / step;
    let last = (iv.lower as i128) + (trips - 1) * step;
    if last > i64::MAX as i128 {
        return None;
    }
    Some((iv.lower, last as i64))
}

#[cfg(test)]
mod tests {
    use super::*;
    use m0::ir::{AccessKind, IV, OffsetValue};

    fn base_access(kind: AccessKind, base: &str) -> Access {
        Access {
    array_length: None,
            kind,
            base: base.into(),
            index: vec![1],
            elem_size: 8,
            offset: OffsetValue::Const(0),
            expr: None,
            indirect: None,
            guard: None,
            range: None,
            index_kind: IndexKind::Affine,
        }
    }

    fn loop_with(accesses: Vec<Access>) -> Loop {
        Loop {
            depth: 1,
            ivs: vec![IV::new("i", 0, 64, 1)],
            body: accesses,
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        }
    }

    fn mod_access(modulus: i64) -> Access {
        Access {
    array_length: None,
            range: Some(RangeExpr::Mod { iv: 0, modulus }),
            ..base_access(AccessKind::Read, "A")
        }
    }

    #[test]
    fn an_affine_loop_has_no_non_affine_dependences() {
        let l = loop_with(vec![
            base_access(AccessKind::Write, "A"),
            base_access(AccessKind::Read, "A"),
        ]);
        assert!(analyze_non_affine_dependences(&l).is_empty());
    }

    #[test]
    fn a_modulo_access_is_runtime_checkable_with_real_bounds() {
        // A[i % 16] = A[i % 16]
        let l = loop_with(vec![
            mod_access(16),
            Access {
    array_length: None,
                range: Some(RangeExpr::Mod { iv: 0, modulus: 16 }),
                ..base_access(AccessKind::Write, "A")
            },
        ]);
        let deps = analyze_non_affine_dependences(&l);
        assert!(!deps.is_empty());
        for d in &deps {
            match &d.dep_type {
                DependenceType::RuntimeCheckable { test } => match test {
                    RuntimeTest::RangeCheck { base, lo, hi } => {
                        assert_eq!(base, "A");
                        assert_eq!(*lo, 0);
                        assert_eq!(*hi, 15);
                    }
                    other => panic!("wrong test: {:?}", other),
                },
                other => panic!("non-affine must never be None: {:?}", other),
            }
            assert!(d.runtime_check.is_some());
            assert!(d.runtime_check.as_deref().unwrap().contains("range check"));
        }
    }

    #[test]
    fn a_min_clamp_range_is_exact() {
        // A[min(i, 10)] over i in [0, 64)
        let l = loop_with(vec![Access {
    array_length: None,
            range: Some(RangeExpr::Min { iv: 0, cap: 10 }),
            ..base_access(AccessKind::Read, "A")
        }]);
        let mut a = NonAffineAnalyzer::new(&l);
        let r = a.compute_range(0);
        assert!(r.is_exact);
        assert_eq!(r.lo, 0);
        assert_eq!(r.hi, 10);
    }

    #[test]
    fn a_max_clamp_range_is_exact() {
        // A[max(i, 8)] over i in [0, 64)
        let l = loop_with(vec![Access {
    array_length: None,
            range: Some(RangeExpr::Max { iv: 0, floor: 8 }),
            ..base_access(AccessKind::Read, "A")
        }]);
        let mut a = NonAffineAnalyzer::new(&l);
        let r = a.compute_range(0);
        assert!(r.is_exact);
        assert_eq!(r.lo, 8);
        assert_eq!(r.hi, 63);
    }

    #[test]
    fn an_indirect_access_with_known_bounds_is_runtime_checkable() {
        // A[B[i]] = A[B[i] + 1] with B[i] = i over [0, 64): the indirection is
        // affine over a known domain, so both sides carry exact bounds
        // ([0,63] and [1,64]) and the pair is checkable rather than opaque.
        let indirect = m0::ir::Indirect {
            base: "B".into(),
            index: vec![1],
            offset: 0,
            table: None,
            domain_lo: 0,
            domain_hi: 64,
        };
        let l = loop_with(vec![
            Access {
    array_length: None,
                indirect: Some(indirect.clone()),
                ..base_access(AccessKind::Write, "A")
            },
            Access {
    array_length: None,
                indirect: Some(m0::ir::Indirect {
                    offset: 1,
                    ..indirect
                }),
                ..base_access(AccessKind::Read, "A")
            },
        ]);
        let deps = analyze_non_affine_dependences(&l);
        assert_eq!(deps.len(), 2, "both ordered pairs");
        for d in &deps {
            // Each pair carries *its source access's* exact range: access 0
            // touches [0,63] and access 1 touches [1,64].
            let (lo, hi) = match d.src {
                0 => (0, 63),
                1 => (1, 64),
                other => panic!("unexpected source access {}", other),
            };
            match &d.dep_type {
                DependenceType::RuntimeCheckable { test } => match test {
                    RuntimeTest::RangeCheck { base, lo: clo, hi: chi } => {
                        assert_eq!(base, "A");
                        assert_eq!(*clo, lo);
                        assert_eq!(*chi, hi);
                    }
                    other => panic!("wrong test: {:?}", other),
                },
                other => panic!("an affine indirection has bounds: {:?}", other),
            }
            let check = d.runtime_check.as_deref().expect("a description");
            assert!(check.contains("indirect through B"), "got {}", check);
        }
    }

    #[test]
    fn a_non_affine_index_kind_is_may_depend() {
        // A product index has no static range in this build.
        let l = loop_with(vec![
            Access {
    array_length: None,
                index_kind: IndexKind::Product(m0::ir::IndexExpr::Mul(
                    Box::new(m0::ir::IndexExpr::IV(0)),
                    Box::new(m0::ir::IndexExpr::IV(0)),
                )),
                ..base_access(AccessKind::Write, "A")
            },
            base_access(AccessKind::Read, "A"),
        ]);
        let deps = analyze_non_affine_dependences(&l);
        assert!(!deps.is_empty());
        for d in &deps {
            assert_eq!(d.dep_type, DependenceType::MayDepend);
        }
    }

    #[test]
    fn non_affine_is_never_reported_as_none() {
        // Every shape this module knows, checked against the one answer it must
        // never give.
        let shapes: Vec<Access> = vec![
            mod_access(8),
            Access {
    array_length: None,
                range: Some(RangeExpr::Min { iv: 0, cap: 4 }),
                ..base_access(AccessKind::Read, "A")
            },
            Access {
    array_length: None,
                range: Some(RangeExpr::Max { iv: 0, floor: 4 }),
                ..base_access(AccessKind::Read, "A")
            },
            Access {
    array_length: None,
                indirect: Some(m0::ir::Indirect {
                    base: "B".into(),
                    index: vec![2],
                    offset: 0,
                    table: None,
                    domain_lo: 0,
                    domain_hi: 64,
                }),
                ..base_access(AccessKind::Read, "A")
            },
            Access {
    array_length: None,
                index_kind: IndexKind::Hash(m0::ir::HashExpr {
                    c: 2654435761,
                    shift: 3,
                    mask: 63,
                }),
                ..base_access(AccessKind::Read, "A")
            },
        ];
        for shape in shapes {
            let l = loop_with(vec![shape, base_access(AccessKind::Write, "A")]);
            for d in analyze_non_affine_dependences(&l) {
                assert_ne!(
                    d.dep_type,
                    DependenceType::None,
                    "a non-affine pair must never be proved independent"
                );
            }
        }
    }

    #[test]
    fn different_bases_are_not_reported() {
        let l = loop_with(vec![
            mod_access(16),
            base_access(AccessKind::Write, "B"),
        ]);
        assert!(analyze_non_affine_dependences(&l).is_empty());
    }

    #[test]
    fn an_indirect_range_is_computed_from_the_indirection_domain() {
        // A[B[i]] with B[i] = 2i over [0, 64) → elements [0, 126]
        let l = loop_with(vec![Access {
    array_length: None,
            indirect: Some(m0::ir::Indirect {
                base: "B".into(),
                index: vec![2],
                offset: 0,
                table: None,
                domain_lo: 0,
                domain_hi: 64,
            }),
            ..base_access(AccessKind::Read, "A")
        }]);
        let mut a = NonAffineAnalyzer::new(&l);
        let r = a.compute_range(0);
        assert!(r.is_exact);
        assert_eq!(r.lo, 0);
        assert_eq!(r.hi, 126);
        assert_eq!(r.stride, 2);
    }

    #[test]
    fn a_negative_indirection_coefficient_swaps_the_bounds() {
        // B[i] = -2i over [0, 64) → elements [-126, 0]
        let l = loop_with(vec![Access {
    array_length: None,
            indirect: Some(m0::ir::Indirect {
                base: "B".into(),
                index: vec![-2],
                offset: 0,
                table: None,
                domain_lo: 0,
                domain_hi: 64,
            }),
            ..base_access(AccessKind::Read, "A")
        }]);
        let mut a = NonAffineAnalyzer::new(&l);
        let r = a.compute_range(0);
        assert_eq!(r.lo, -126);
        assert_eq!(r.hi, 0);
    }

    #[test]
    fn disjoint_ranges_are_disjoint_and_overlapping_ones_are_not() {
        let a = IndexRange { lo: 0, hi: 3, stride: 1, is_exact: true };
        let b = IndexRange { lo: 8, hi: 11, stride: 1, is_exact: true };
        let c = IndexRange { lo: 2, hi: 9, stride: 1, is_exact: true };
        let u = IndexRange::unknown();
        assert!(a.disjoint(&b));
        assert!(!a.disjoint(&c));
        assert!(!a.disjoint(&u), "an inexact range proves nothing");
    }

    #[test]
    fn check_disjoint_answers_from_the_ranges() {
        let l = loop_with(vec![
            Access {
    array_length: None,
                range: Some(RangeExpr::Mod { iv: 0, modulus: 4 }),
                ..base_access(AccessKind::Read, "A")
            },
            Access {
    array_length: None,
                range: Some(RangeExpr::Mod { iv: 0, modulus: 8 }),
                ..base_access(AccessKind::Read, "A")
            },
        ]);
        let mut a = NonAffineAnalyzer::new(&l);
        assert_eq!(a.check_disjoint(0, 1), DisjointResult::Overlapping);
    }

    #[test]
    fn a_runtime_check_is_generated_only_with_a_real_range() {
        let l = loop_with(vec![
            mod_access(16),
            Access {
    array_length: None,
                indirect: Some(m0::ir::Indirect {
                    base: "B".into(),
                    index: vec![1],
                    offset: 0,
                    table: None,
                    domain_lo: 0,
                    domain_hi: 64,
                }),
                ..base_access(AccessKind::Read, "A")
            },
        ]);
        let mut a = NonAffineAnalyzer::new(&l);
        let check = a.generate_runtime_check(0, 1).expect("access 0 has a range");
        match check.to_runtime_test() {
            RuntimeTest::RangeCheck { base, lo, hi } => {
                assert_eq!(base, "A");
                assert_eq!(lo, 0);
                assert_eq!(hi, 15);
            }
            other => panic!("wrong test: {:?}", other),
        }
    }

    #[test]
    fn no_range_means_no_invented_check() {
        // Two hash-indexed accesses: no static range on either side, so there
        // is nothing a range guard could honestly test.
        let hashed = Access {
    array_length: None,
            index_kind: IndexKind::Hash(m0::ir::HashExpr {
                c: 2654435761,
                shift: 3,
                mask: 63,
            }),
            ..base_access(AccessKind::Read, "A")
        };
        let l = loop_with(vec![hashed.clone(), hashed]);
        let mut a = NonAffineAnalyzer::new(&l);
        assert!(a.generate_runtime_check(0, 1).is_none());
    }

    // --- structured facts --------------------------------------------------

    fn indirect_access(index: Vec<i64>, offset: i64) -> Access {
        Access {
    array_length: None,
            indirect: Some(m0::ir::Indirect {
                base: "B".into(),
                index,
                offset,
                table: None,
                domain_lo: 0,
                domain_hi: 64,
            }),
            ..base_access(AccessKind::Read, "A")
        }
    }

    #[test]
    fn a_periodic_access_is_classified_with_its_period_and_bounds() {
        let l = loop_with(vec![mod_access(16)]);
        let facts = analyze_non_affine_facts(&l);
        assert_eq!(facts.len(), 1);
        let f = &facts[0];
        assert_eq!(f.access, 0);
        assert_eq!(f.base, "A");
        assert_eq!(
            f.pattern,
            NonAffinePattern::Periodic { iv: 0, period: 16 }
        );
        let range = f.range.as_ref().expect("a modulus is an exact bound");
        assert_eq!((range.lo, range.hi), (0, 15));
        assert!(range.is_exact);
    }

    #[test]
    fn a_clamped_access_is_classified_with_its_bounds() {
        let l = loop_with(vec![Access {
    array_length: None,
            range: Some(RangeExpr::Min { iv: 0, cap: 10 }),
            ..base_access(AccessKind::Read, "A")
        }]);
        let facts = analyze_non_affine_facts(&l);
        assert_eq!(
            facts[0].pattern,
            NonAffinePattern::Clamped { iv: 0, bound: 10, is_min: true }
        );
        let range = facts[0].range.as_ref().expect("a clamp over a known IV is exact");
        assert_eq!((range.lo, range.hi), (0, 10));
    }

    #[test]
    fn an_indirect_access_is_classified_with_its_stride_and_bounds() {
        let l = loop_with(vec![indirect_access(vec![2], 0)]);
        let facts = analyze_non_affine_facts(&l);
        assert_eq!(
            facts[0].pattern,
            NonAffinePattern::Indirect {
                indirect_base: "B".to_string(),
                stride: 2
            }
        );
        let range = facts[0].range.as_ref().expect("an affine indirection is exact");
        assert_eq!((range.lo, range.hi, range.stride), (0, 126, 2));
    }

    // --- the two IR encodings of a range expression -------------------------

    fn index_kind_range_access(kind: AccessKind, range: RangeExpr) -> Access {
        Access {
    array_length: None,
            index_kind: IndexKind::Range(range),
            ..base_access(kind, "A")
        }
    }

    #[test]
    fn an_index_kind_range_modulo_carries_its_bounds() {
        // The IR encodes a range expression either on `Access::range` or on
        // `IndexKind::Range`; both must yield the same provable bounds.
        let l = loop_with(vec![index_kind_range_access(
            AccessKind::Write,
            RangeExpr::Mod { iv: 0, modulus: 16 },
        )]);
        let facts = analyze_non_affine_facts(&l);
        assert_eq!(
            facts[0].pattern,
            NonAffinePattern::Periodic { iv: 0, period: 16 }
        );
        let range = facts[0]
            .range
            .as_ref()
            .expect("the index_kind encoding is a bound too");
        assert_eq!((range.lo, range.hi), (0, 15));
        assert!(range.is_exact);
    }

    #[test]
    fn an_index_kind_range_clamp_carries_its_bounds() {
        let l = loop_with(vec![index_kind_range_access(
            AccessKind::Read,
            RangeExpr::Min { iv: 0, cap: 10 },
        )]);
        let facts = analyze_non_affine_facts(&l);
        assert_eq!(
            facts[0].pattern,
            NonAffinePattern::Clamped { iv: 0, bound: 10, is_min: true }
        );
        let range = facts[0]
            .range
            .as_ref()
            .expect("the index_kind encoding is a bound too");
        assert_eq!((range.lo, range.hi), (0, 10));
    }

    #[test]
    fn an_index_kind_range_pair_is_runtime_checkable() {
        // Both encodings feed the same pair machinery: a modulo pair encoded
        // on the index kind is checkable rather than opaque.
        let l = loop_with(vec![
            index_kind_range_access(AccessKind::Write, RangeExpr::Mod { iv: 0, modulus: 16 }),
            index_kind_range_access(AccessKind::Read, RangeExpr::Mod { iv: 0, modulus: 16 }),
        ]);
        let deps = analyze_non_affine_dependences(&l);
        assert_eq!(deps.len(), 2);
        for d in &deps {
            match &d.dep_type {
                DependenceType::RuntimeCheckable { test } => match test {
                    RuntimeTest::RangeCheck { base, lo, hi } => {
                        assert_eq!(base, "A");
                        assert_eq!((*lo, *hi), (0, 15));
                    }
                    other => panic!("wrong test: {:?}", other),
                },
                other => panic!("a bounded non-affine pair is checkable: {:?}", other),
            }
        }
    }

    #[test]
    fn the_range_field_takes_precedence_over_the_index_kind() {
        // m0's checker reads the field first; when both encodings are present
        // and disagree, the field is the authority — in the classification
        // and in the bounds alike.
        let l = loop_with(vec![Access {
    array_length: None,
            range: Some(RangeExpr::Mod { iv: 0, modulus: 8 }),
            index_kind: IndexKind::Range(RangeExpr::Mod { iv: 0, modulus: 32 }),
            ..base_access(AccessKind::Read, "A")
        }]);
        let facts = analyze_non_affine_facts(&l);
        assert_eq!(
            facts[0].pattern,
            NonAffinePattern::Periodic { iv: 0, period: 8 }
        );
        let range = facts[0].range.as_ref().expect("a bound");
        assert_eq!((range.lo, range.hi), (0, 7));
    }

    #[test]
    fn an_opaque_access_claims_no_bounds() {
        let hashed = Access {
    array_length: None,
            index_kind: IndexKind::Hash(m0::ir::HashExpr {
                c: 2654435761,
                shift: 3,
                mask: 63,
            }),
            ..base_access(AccessKind::Read, "A")
        };
        let l = loop_with(vec![hashed]);
        let facts = analyze_non_affine_facts(&l);
        assert!(matches!(facts[0].pattern, NonAffinePattern::Opaque { .. }));
        assert!(facts[0].range.is_none(), "no bound may be claimed");
    }

    #[test]
    fn an_affine_access_has_no_fact() {
        let l = loop_with(vec![base_access(AccessKind::Read, "A")]);
        let analyzer = NonAffineAnalyzer::new(&l);
        assert!(analyzer.fact(0).is_none());
        assert!(analyzer.facts().is_empty());
        assert!(analyze_non_affine_facts(&l).is_empty());
    }

    #[test]
    fn a_parametric_offset_makes_the_indirect_range_inexact() {
        // A[B[i] + p] with a runtime parameter p: the constant part alone is
        // not the offset, so no exact range may be claimed — and the pair
        // degrades to MayDepend rather than to a wrong bound.
        let l = loop_with(vec![
            Access {
    array_length: None,
                offset: OffsetValue::Param(m0::param_expr::ParamExpr::Param("p".into())),
                ..indirect_access(vec![1], 0)
            },
            base_access(AccessKind::Write, "A"),
        ]);
        let facts = analyze_non_affine_facts(&l);
        assert!(facts[0].range.is_none(), "a parametric offset is not a bound");
        let deps = analyze_non_affine_dependences(&l);
        assert_eq!(deps.len(), 2, "both ordered pairs");
        for d in &deps {
            assert_eq!(d.dep_type, DependenceType::MayDepend);
        }
    }

    #[test]
    fn a_table_indirection_has_no_exact_range() {
        // M2a.5's literal table: its injectivity is not proved here, so the
        // affine coefficients are not the whole story.
        let l = loop_with(vec![Access {
    array_length: None,
            indirect: Some(m0::ir::Indirect {
                base: "B".into(),
                index: vec![1],
                offset: 0,
                table: Some(vec![0, 1, 2, 3]),
                domain_lo: 0,
                domain_hi: 64,
            }),
            ..base_access(AccessKind::Read, "A")
        }]);
        let facts = analyze_non_affine_facts(&l);
        assert!(facts[0].range.is_none());
    }

    #[test]
    fn a_deeper_nest_indirection_has_no_exact_range() {
        // A depth-2 nest's indirection carries one coefficient per IV; reading
        // only the first would under-state the range.
        let mut l = loop_with(vec![indirect_access(vec![1, 1], 0)]);
        l.depth = 2;
        l.ivs.push(IV::new("j", 0, 8, 1));
        let facts = analyze_non_affine_facts(&l);
        assert!(facts[0].range.is_none());
    }

    #[test]
    fn a_pair_fact_records_the_pattern_ranges_and_checks() {
        // A[i % 16] = A[i % 16]: same period on both sides, overlapping range.
        let l = loop_with(vec![mod_access(16), mod_access(16)]);
        let pairs = analyze_non_affine_pair_facts(&l);
        assert_eq!(pairs.len(), 2, "both ordered pairs");
        let fact = &pairs[0];
        assert_eq!((fact.src, fact.dst), (0, 1));
        assert_eq!(fact.base, "A");
        assert_eq!(fact.pattern, NonAffinePattern::Periodic { iv: 0, period: 16 });
        assert_eq!(fact.disjoint, DisjointResult::Overlapping);
        // The modulo check is the exact collision condition, so it comes first.
        match &fact.checks[0] {
            RuntimeTest::ModuloCheck { base, modulus } => {
                assert_eq!(base, "A");
                assert_eq!(*modulus, 16);
            }
            other => panic!("wrong check: {:?}", other),
        }
        assert!(fact.checks.len() >= 2, "the ranges are guarded too");
    }

    #[test]
    fn a_pair_fact_records_provable_disjointness() {
        // A[min(i, 4)] vs A[max(i, 8)] over i in [0, 64): [0,4] and [8,63]
        // provably miss each other.
        let l = loop_with(vec![
            Access {
    array_length: None,
                range: Some(RangeExpr::Min { iv: 0, cap: 4 }),
                ..base_access(AccessKind::Read, "A")
            },
            Access {
    array_length: None,
                range: Some(RangeExpr::Max { iv: 0, floor: 8 }),
                ..base_access(AccessKind::Read, "A")
            },
        ]);
        let pairs = analyze_non_affine_pair_facts(&l);
        assert_eq!(pairs[0].disjoint, DisjointResult::Disjoint);
        // Disjointness is a fact, not a proved-absent dependence: the
        // non-affine analyzer never reports None.
        for d in analyze_non_affine_dependences(&l) {
            assert_ne!(d.dep_type, DependenceType::None);
        }
    }

    #[test]
    fn an_opaque_pair_has_no_checks() {
        let hashed = Access {
    array_length: None,
            index_kind: IndexKind::Hash(m0::ir::HashExpr {
                c: 2654435761,
                shift: 3,
                mask: 63,
            }),
            ..base_access(AccessKind::Read, "A")
        };
        let l = loop_with(vec![hashed.clone(), hashed]);
        let pairs = analyze_non_affine_pair_facts(&l);
        assert_eq!(pairs[0].disjoint, DisjointResult::Unknown);
        assert!(pairs[0].checks.is_empty(), "nothing can be honestly checked");
    }

    #[test]
    fn differing_periods_get_no_modulo_check() {
        // A[i % 4] vs A[i % 8]: `i % 4 == j % 4` is not the collision
        // condition, so no modulo check is claimed.
        let l = loop_with(vec![mod_access(4), mod_access(8)]);
        let pairs = analyze_non_affine_pair_facts(&l);
        assert!(pairs[0]
            .checks
            .iter()
            .all(|c| !matches!(c, RuntimeTest::ModuloCheck { .. })));
    }
}
