//! PC-SSA effects & dependency contracts — pc_ssa.md Phase 7 + correction #2.
use super::ids::{BlockId, EdgeId, InstId, ValueId};
use crate::ir::facts::grammar::Fact;
use std::collections::{BTreeMap, BTreeSet, HashMap};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub enum AtomicOrdering { Relaxed, Acquire, Release, AcqRel, SeqCst }
impl AtomicOrdering { pub fn join(self, o: Self) -> Self { if (self as u8) <= (o as u8) { o } else { self } } } // weakest satisfying both... (document)

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub enum Location {
    Scalar(ValueId),
    Field(ValueId, u32),
    AllFields(ValueId),
    Elements(ValueId),
    AnyElements,
    Globals,
    BumpState,
    Top,
}
impl Location { pub fn is_mutable(&self) -> bool { !matches!(self, Location::Scalar(_)) } }

impl Location {
    /// May two abstract locations denote overlapping memory?
    ///
    /// Fail-closed (BASELINE finding F3; DORADD-footprint audit P0 bug 2):
    /// two locations overlap unless they are *provably* disjoint. Only two
    /// shapes are provably disjoint:
    ///
    /// * two **distinct SSA scalars** — the unique-definition invariant makes
    ///   them different values, and a scalar is a register value, not memory
    ///   (`MemorySsa` maps `Location::Scalar` to no location at all, and
    ///   [`Location::is_mutable`] excludes it);
    /// * two **fixed fields of the same base** at different offsets —
    ///   distinct slots of one object.
    ///
    /// Everything else overlaps, including the hierarchical pairs
    /// (`AllFields(base)` covers every `Field(base, _)`; `AnyElements` covers
    /// every `Elements(_)`), the singleton runtime locations, and **every
    /// pair whose bases are different SSA values**: two values may denote the
    /// same object, and this predicate has no access to the `NoAlias`
    /// witnesses that could prove them disjoint — that proof lives in
    /// [`crate::ir::facts::witness::no_alias`] and is consulted by the
    /// consumers that own the fact set (e.g. `verify::spp::verify_relations`).
    pub fn overlaps(&self, o: &Self) -> bool {
        use Location::*;
        match (self, o) {
            // An unknown location may be anything.
            (Top, _) | (_, Top) => true,
            // Distinct SSA values never denote the same scalar.
            (Scalar(a), Scalar(b)) => a == b,
            // A scalar is a register value, not a memory location.
            (Scalar(_), _) | (_, Scalar(_)) => false,
            // Distinct fixed slots of one object are disjoint; different
            // bases may alias, so they overlap unless proved disjoint.
            (Field(a, k1), Field(b, k2)) => a != b || k1 == k2,
            // Every remaining pair overlaps: AllFields vs Field/Element of
            // the same base, AnyElements vs any element store, Elements vs
            // Elements on different (possibly aliasing) bases, Globals vs an
            // object location (the global object may be the base), ...
            _ => true,
        }
    }
}

pub const LOCATION_CAP: usize = 8;
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct LocationSet { locs: BTreeSet<Location>, top: bool }
impl LocationSet {
    pub fn new() -> Self { Self::default() }
    pub fn pure() -> Self { Self::default() }
    pub fn top() -> Self { Self { locs: BTreeSet::new(), top: true } }
    pub fn insert(&mut self, l: Location) { if self.top { return; } if l == Location::Top { self.top = true; self.locs.clear(); return; } self.locs.insert(l); if self.locs.len() > LOCATION_CAP { self.top = true; self.locs.clear(); } }
    pub fn contains(&self, l: &Location) -> bool { self.top || self.locs.contains(l) }
    /// Do the two sets share at least one location? Fail-closed: a location
    /// pair overlaps unless [`Location::overlaps`] proves it disjoint, so an
    /// `AllFields(base)` write intersects a `Field(base, key)` read, an
    /// `AnyElements` write intersects every `Elements(_)` access, and two
    /// different SSA bases overlap (they may alias) unless a `NoAlias` fact
    /// — invisible here — proves them disjoint. A top (unknown) set
    /// intersects everything, empty side included: a caller must never
    /// commute across an unknown footprint.
    pub fn intersects(&self, o: &Self) -> bool {
        if self.top || o.top { return true; }
        self.locs.iter().any(|l| o.locs.iter().any(|m| l.overlaps(m)))
    }
    pub fn is_empty(&self) -> bool { !self.top && self.locs.is_empty() }
    pub fn is_top(&self) -> bool { self.top }
    pub fn len(&self) -> usize { if self.top { usize::MAX } else { self.locs.len() } }
    pub fn iter(&self) -> impl Iterator<Item = &Location> { self.locs.iter() }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct EffectSummary {
    pub reads: LocationSet,
    pub writes: LocationSet,
    pub may_call_user_code: bool,
    pub may_call_host: bool,
    pub may_reenter: bool,
    pub may_throw: bool,
    pub may_allocate: bool,
    pub may_safepoint: bool,
    pub may_suspend: bool,
    pub may_access_shared_memory: bool,
    pub atomic_ordering: Option<AtomicOrdering>,
    /// DORADD Phase 1a: the explicit read/write footprint of this effect.
    ///
    /// [`Footprint::unknown`] — the value every constructor that has no
    /// computed footprint installs — means "not computed": it overlaps
    /// everything and proves nothing, so an effect summary that never
    /// computed a footprint behaves exactly as it did before this field
    /// existed. The field is *declarative*: nothing in the reorder or
    /// invalidation rules reads it yet (Phase 1a changes no rule), and the
    /// producer may only fill it in from established facts
    /// ([`emit_declared_footprint`]), with the independent verifier
    /// re-deriving it ([`verify_summary_footprint`], finding F3).
    pub footprint: Footprint,
}
impl EffectSummary {
    pub fn pure() -> Self { Self { reads: LocationSet::pure(), writes: LocationSet::pure(), may_call_user_code: false, may_call_host: false, may_reenter: false, may_throw: false, may_allocate: false, may_safepoint: false, may_suspend: false, may_access_shared_memory: false, atomic_ordering: None, footprint: Footprint::unknown() } }
    pub fn may_gc(&self) -> bool { self.may_allocate || self.may_safepoint }
    pub fn is_observable(&self) -> bool { self.may_call_user_code || self.may_call_host || self.may_reenter || self.may_suspend || self.may_access_shared_memory }
    pub fn conversion() -> Self { let mut e = Self::pure(); e.may_call_user_code = true; e.may_throw = true; e.reads = LocationSet::top(); e } // ToPrimitive/ToString/ToNumber: observable + unknown calls
    /// Attach a computed footprint. The only way a *known* footprint
    /// reaches this field outside tests: the producer
    /// ([`emit_declared_footprint`]) builds it and the verifier
    /// ([`verify_summary_footprint`]) has already re-derived it.
    pub fn with_footprint(mut self, fp: Footprint) -> Self { self.footprint = fp; self }
    /// Is the attached footprint a computed one (as opposed to the
    /// fail-closed unknown default)?
    pub fn has_known_footprint(&self) -> bool { !self.footprint.is_unknown() }

    /// May this summary's footprint drive fact invalidation (DORADD
    /// Phase 1b)?
    ///
    /// The producer's own effect gate, re-checked by the consumer so a
    /// forged summary cannot buy precision it has not proved: a footprint
    /// only means something when the effect is **not observable** (no user
    /// code, no host call, no re-entry, no suspension, no shared memory —
    /// finding F1/C1), **cannot throw**, **cannot safepoint**, and its
    /// coarse write set is not `Top`. Anything else falls back to the
    /// Phase-0 coarse rules, which is why this gate can only ever make the
    /// footprint relation agree with — or be stricter than — Phase 0, never
    /// looser.
    pub fn footprint_admits_invalidation(&self) -> bool {
        self.has_known_footprint()
            && !self.is_observable()
            && !self.may_throw
            && !self.may_safepoint
            && !self.writes.is_top()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PropertyKey { Static(u32), Dynamic }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum AliasClass { Scalar(ValueId), Property { base: ValueId, key: PropertyKey }, Element { base: ValueId }, Top }
impl AliasClass {
    /// May two accesses through these classes touch the same memory?
    ///
    /// Fail-closed (BASELINE finding F3; DORADD-footprint audit P0 bug 3):
    /// the answer is "may alias" unless the classes *prove* disjointness.
    ///
    /// * a **dynamic** property key may be any key, so it aliases every key
    ///   of the same base — including a static key and the base's element
    ///   store (`obj[k]` can be an element access);
    /// * **different bases may alias**: two SSA values can denote the same
    ///   object (a parameter and a load of it, two loads of one field, ...).
    ///   This predicate cannot see the independently witnessed `NoAlias`
    ///   facts ([`crate::ir::facts::witness::no_alias`]) that would prove two
    ///   bases disjoint, so it answers conservatively;
    /// * only distinct SSA scalars and distinct static fields of one base are
    ///   proved disjoint.
    pub fn may_alias(&self, o: &Self) -> bool {
        use AliasClass::*;
        match (self, o) {
            // An unknown class may alias anything.
            (Top, _) | (_, Top) => true,
            // Distinct SSA values never denote the same scalar.
            (Scalar(a), Scalar(b)) => a == b,
            // A scalar is a register value, not a heap location.
            (Scalar(_), _) | (_, Scalar(_)) => false,
            // Property vs property: the same base aliases when the keys may
            // denote the same property (equal, or either one dynamic);
            // different bases may be the same object (conservative).
            (Property { base: a, key: k1 }, Property { base: b, key: k2 }) => {
                a != b
                    || k1 == k2
                    || matches!(k1, PropertyKey::Dynamic)
                    || matches!(k2, PropertyKey::Dynamic)
            }
            // Element vs element: the same base obviously aliases, and two
            // different bases may be the same array (conservative — no
            // `NoAlias` witness is visible to this predicate).
            (Element { .. }, Element { .. }) => true,
            // Property vs element: different bases may be the same object;
            // on one base a dynamic key may be an index into the element
            // store, while a static named field cannot.
            (Property { base: a, key: k }, Element { base: b })
            | (Element { base: b }, Property { base: a, key: k }) => {
                a != b || matches!(k, PropertyKey::Dynamic)
            }
        }
    }
}

/// Reorder rule (pc_ssa.md §5.3): commute iff writes∩reads empty both ways
/// AND writes∩writes empty AND no MayGC AND no observable/IO AND neither
/// may_throw. The write/write clause is the WAW hazard: the later of two
/// writes to overlapping locations must stay last, so two such writes never
/// commute — in either order (DORADD-footprint audit P0 bug 1).
pub fn can_commute(e1: &EffectSummary, e2: &EffectSummary) -> bool {
    if e1.may_gc() || e2.may_gc() { return false; }
    if e1.is_observable() || e2.is_observable() { return false; }
    if e1.may_throw || e2.may_throw { return false; }
    if e1.atomic_ordering.is_some() || e2.atomic_ordering.is_some() { return false; }
    !e1.writes.intersects(&e2.reads)
        && !e2.writes.intersects(&e1.reads)
        && !e1.writes.intersects(&e2.writes)
}

#[derive(Debug, Clone, Default)]
pub struct DependencyGraph { pub edges: BTreeMap<InstId, BTreeSet<InstId>> }
impl DependencyGraph {
    pub fn new() -> Self { Self::default() }
    pub fn add_dependency(&mut self, a: InstId, b: InstId) { self.edges.entry(a).or_default().insert(b); }
    pub fn must_not_reorder_before(&self, a: InstId, b: InstId) -> bool {
        // transitive reachability, deterministic DFS
        let mut seen = BTreeSet::new(); let mut stack = vec![a];
        while let Some(x) = stack.pop() { if x == b { return true; } if seen.insert(x) { if let Some(succ) = self.edges.get(&x) { for &s in succ { stack.push(s); } } } }
        false
    }
}

/// Invalidation: unknown call invalidates reachable escaped + mutable state, NOT immutable constants.
pub fn invalidate_on_unknown_call<'a>(locs: impl Iterator<Item = &'a Location>) -> Vec<Location> {
    locs.filter(|l| l.is_mutable()).cloned().collect()
}

// =====================================================================
// DORADD Phase 1 — explicit read/write footprints
//
// The coarse `Location`/`LocationSet` model above answers "may these two
// effects touch the same memory?" with one bit per *category*. That is
// sound but blunt: a store of one element of a typed array kills every
// fact about that array's backing, and a store through one array kills
// every fact about a *different* array, because two SSA values may denote
// the same object and the coarse model cannot see the `NoAlias`
// witnesses that would prove them distinct.
//
// A `Footprint` is the explicit, checkable answer: the exact read/write
// *regions* an effect touches — half-open backing-lease byte intervals,
// element-index intervals, fixed field slots, static property-key sets,
// and the lease lifetime itself — stamped with the world epoch it was
// computed against. Two footprints are disjoint only when the region
// arithmetic (or an admitted `NoAlias` witness) *proves* it; everything
// else, `Top` included, overlaps (BASELINE finding F3, fail closed).
//
// The producer (`ir::pcssa::memory::derive_footprint`) computes a
// footprint from an op and its *admitted facts* only; the independent
// verifier (`verify::doradd0::verify_footprints`) re-derives it and
// rejects a mismatch. A write to lease interval A therefore cannot kill
// `StableBacking`/`NoAlias` of a disjoint interval B — the DORADD
// admission win — but only when that disjointness is witnessed.
// =====================================================================

/// A half-open byte interval `[start, end)` inside one base's backing
/// lease (the data area of a typed array).
///
/// The endpoints are `u64` and every constructor is overflow-safe: an
/// interval whose `start + len` overflows has no representable end, so
/// [`LeaseInterval::new`] refuses it and the caller must fail closed to
/// [`FootprintRegion::Top`] rather than wrap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub struct LeaseInterval {
    /// The base value whose backing lease the interval lies in.
    pub base: ValueId,
    /// First byte covered (inclusive).
    pub start: u64,
    /// One past the last byte covered (exclusive).
    pub end: u64,
}

impl LeaseInterval {
    /// Overflow-safe constructor. `None` when `start + len` overflows
    /// `u64` — the interval is then not representable and the caller must
    /// not fall back to a wrapped one.
    pub fn new(base: ValueId, start: u64, len: u64) -> Option<Self> {
        let end = start.checked_add(len)?;
        Some(Self { base, start, end })
    }

    /// An interval covers no bytes (`len == 0`); it is disjoint from
    /// everything, including itself.
    pub fn is_empty(&self) -> bool {
        self.start >= self.end
    }

    /// The number of bytes covered.
    pub fn len(&self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    /// Is `byte` inside the half-open interval?
    pub fn contains(&self, byte: u64) -> bool {
        byte >= self.start && byte < self.end
    }

    /// Half-open disjointness: `[a, b)` and `[c, d)` are disjoint exactly
    /// when `b <= c` or `d <= a`. Touching endpoints (`b == c`) are
    /// disjoint — the intervals share no byte.
    pub fn is_disjoint(&self, o: &Self) -> bool {
        self.end <= o.start || o.end <= self.start
    }

    /// The complement of [`LeaseInterval::is_disjoint`].
    pub fn overlaps(&self, o: &Self) -> bool {
        !self.is_disjoint(o)
    }

    /// The smallest interval covering both (same base).
    pub fn hull(&self, o: &Self) -> Self {
        Self {
            base: self.base,
            start: self.start.min(o.start),
            end: self.end.max(o.end),
        }
    }
}

/// One region of an explicit footprint.
///
/// The variants are deliberately fine-grained: disjointness is decided by
/// the region shapes alone (same base, disjoint intervals / key sets), and
/// everything rooted at *different* bases needs an admitted `NoAlias`
/// witness — the Phase-0 rule, unchanged.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub enum FootprintRegion {
    /// A half-open byte interval of `base`'s backing lease: the data area
    /// of a typed array (`TypedArrayLoad`/`TypedArrayStore`).
    Lease(LeaseInterval),
    /// A half-open element-index interval `[lo, hi)` of `base`'s element
    /// storage: a JS array's elements (`LoadElem`/`StoreElem`). The unit
    /// is *elements*, never bytes, so it is never compared against a
    /// [`FootprintRegion::Lease`] interval.
    Elems {
        /// The array whose element storage is accessed.
        base: ValueId,
        /// First element index covered (inclusive).
        lo: u64,
        /// One past the last element index covered (exclusive).
        hi: u64,
    },
    /// The lease *lifetime* of `base`: its length slot, detached flag and
    /// backing pointer. Only a metadata write (a detach / resize / free,
    /// which surfaces as one) or an unknown write touches it — a write to
    /// the lease's data bytes does not, which is what keeps
    /// `StableBacking` alive across element stores.
    LeaseMeta {
        /// The base whose lease metadata is touched.
        base: ValueId,
    },
    /// One fixed field slot of `base`, by byte offset (`Load`/`Store`).
    Field {
        /// The object whose field is accessed.
        base: ValueId,
        /// The field's byte offset.
        offset: u32,
    },
    /// One static property key of `base` (`GetProp`/`SetProp` whose key
    /// is a proven constant). Distinct keys of one base are distinct
    /// slots.
    Prop {
        /// The object whose property is accessed.
        base: ValueId,
        /// The static key id.
        key: u32,
    },
    /// Every property of `base`: a dynamic property key (`obj[k]`).
    PropsAll {
        /// The object whose whole property set is touched.
        base: ValueId,
    },
    /// Unknown region — overlaps everything (fail closed).
    Top,
}

impl FootprintRegion {
    /// The base value this region is rooted at, if any.
    pub fn base(&self) -> Option<ValueId> {
        match self {
            FootprintRegion::Lease(i) => Some(i.base),
            FootprintRegion::Elems { base, .. }
            | FootprintRegion::LeaseMeta { base }
            | FootprintRegion::Field { base, .. }
            | FootprintRegion::Prop { base, .. }
            | FootprintRegion::PropsAll { base } => Some(*base),
            FootprintRegion::Top => None,
        }
    }

    /// May two regions denote overlapping memory?
    ///
    /// Fail-closed (BASELINE finding F3; the DORADD Phase-0 rules): the
    /// answer is "may overlap" unless the region shapes *prove* otherwise.
    ///
    /// Proved disjoint (no witness needed):
    ///
    /// * disjoint byte intervals of the **same** base's lease;
    /// * disjoint element-index intervals of the **same** base;
    /// * distinct fixed field offsets of the **same** base;
    /// * distinct static property keys of the **same** base;
    /// * a lease's data bytes vs the **same** base's lease metadata (an
    ///   element store cannot detach or resize the backing).
    ///
    /// Everything else overlaps, including the hierarchical pairs (a
    /// dynamic key covers every key and the element store; a metadata
    /// write is touched by every property write, because a property write
    /// can be a `length` write that resizes), and **every pair whose
    /// bases are different SSA values** — two values may denote the same
    /// object, and this predicate has no access to the `NoAlias`
    /// witnesses that could prove them distinct. The caller supplies
    /// those through `no_alias`; without one, different bases overlap.
    pub fn overlaps(&self, o: &Self, no_alias: &dyn Fn(ValueId, ValueId) -> bool) -> bool {
        use FootprintRegion::*;
        match (self, o) {
            // An unknown region may be anything.
            (Top, _) | (_, Top) => true,
            // ---- same base, same kind: the interval / set arithmetic decides ----
            (Lease(a), Lease(b)) if a.base == b.base => a.overlaps(b),
            (
                Elems { base: x, lo: l1, hi: h1 },
                Elems { base: y, lo: l2, hi: h2 },
            ) if x == y => !(*h1 <= *l2 || *h2 <= *l1),
            (Field { base: x, offset: o1 }, Field { base: y, offset: o2 }) if x == y => o1 == o2,
            (Prop { base: x, key: k1 }, Prop { base: y, key: k2 }) if x == y => k1 == k2,
            // A lease's data bytes never touch its own metadata: an element
            // store cannot detach or resize the backing. This is the rule
            // that keeps `StableBacking` alive across element stores.
            (LeaseMeta { base: x }, Lease(i)) | (Lease(i), LeaseMeta { base: x })
                if *x == i.base =>
            {
                false
            }
            // ---- everything else ----
            // Different bases may denote the same object, so they overlap
            // unless an admitted `NoAlias` witness proves them distinct.
            // The same base with an unhandled pair (a dynamic key vs a
            // fixed slot, a property write vs the element store or the
            // lease metadata — a property write can be a `length` write
            // that resizes — a field slot vs a property key, whose
            // key→offset map is not visible here) overlaps: fail closed.
            _ => match (self.base(), o.base()) {
                (Some(a), Some(b)) if a != b => !no_alias(a, b),
                _ => true,
            },
        }
    }

    /// `true` when the two regions are *provably* disjoint under `no_alias`.
    pub fn is_disjoint(&self, o: &Self, no_alias: &dyn Fn(ValueId, ValueId) -> bool) -> bool {
        !self.overlaps(o, no_alias)
    }

    /// Does `self` cover every byte / element / slot `other` denotes?
    ///
    /// A coarser region covers a finer one of the same base: a whole-object
    /// region covers every region of that object, a wider interval covers
    /// a narrower one. `Top` covers nothing checkable (and a `complete`
    /// footprint never carries it). Used by the independent verifier to
    /// tell a *widened* claim (sound but lazy) from a *narrowed* one
    /// (unsound).
    pub fn covers(&self, other: &Self) -> bool {
        use FootprintRegion::*;
        match (self, other) {
            (PropsAll { base: x }, r) => r.base() == Some(*x),
            (LeaseMeta { base: x }, LeaseMeta { base: y }) => x == y,
            (Lease(a), Lease(b)) => {
                a.base == b.base && b.start >= a.start && b.end <= a.end
            }
            (
                Elems { base: x, lo: l1, hi: h1 },
                Elems { base: y, lo: l2, hi: h2 },
            ) => x == y && *l2 >= *l1 && *h2 <= *h1,
            (Field { base: x, offset: o1 }, Field { base: y, offset: o2 }) => {
                x == y && o1 == o2
            }
            (Prop { base: x, key: k1 }, Prop { base: y, key: k2 }) => x == y && k1 == k2,
            _ => false,
        }
    }
}

/// The explicit read/write footprint of one effect (DORADD Phase 1).
///
/// `complete == false` is the *unknown* footprint: it overlaps everything
/// and may never prove disjointness. That is the default, so an effect
/// summary without a computed footprint behaves exactly as it did before
/// this type existed (fail closed).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize)]
pub struct Footprint {
    /// The regions read.
    pub reads: BTreeSet<FootprintRegion>,
    /// The regions written.
    pub writes: BTreeSet<FootprintRegion>,
    /// The world epoch this footprint was computed against. A footprint
    /// stamped with any other epoch is stale and must be refused, never
    /// trusted: the region arithmetic was derived from a world that no
    /// longer holds.
    pub epoch: u64,
    /// `false` = not computed (or `Top`): overlaps everything.
    pub complete: bool,
}

impl Footprint {
    /// The unknown footprint: overlaps everything, proves nothing.
    pub fn unknown() -> Self {
        Self {
            reads: BTreeSet::new(),
            writes: BTreeSet::new(),
            epoch: 0,
            complete: false,
        }
    }

    /// Is this the unknown (fail-closed) footprint?
    pub fn is_unknown(&self) -> bool {
        !self.complete
    }

    /// A computed footprint over explicit region sets.
    pub fn known(
        reads: BTreeSet<FootprintRegion>,
        writes: BTreeSet<FootprintRegion>,
        epoch: u64,
    ) -> Self {
        Self {
            reads,
            writes,
            epoch,
            complete: true,
        }
    }

    /// A computed footprint that touches no memory.
    pub fn pure(epoch: u64) -> Self {
        Self::known(BTreeSet::new(), BTreeSet::new(), epoch)
    }

    /// Does any write region of `self` overlap any read region of `other`?
    ///
    /// Fail-closed: an unknown footprint on either side kills.
    pub fn write_kills_read(
        &self,
        other: &Self,
        no_alias: &dyn Fn(ValueId, ValueId) -> bool,
    ) -> bool {
        if self.is_unknown() || other.is_unknown() {
            return true;
        }
        self.writes
            .iter()
            .any(|w| other.reads.iter().any(|r| w.overlaps(r, no_alias)))
    }

    /// Does any write region of `self` overlap `region`?
    pub fn kills_region(
        &self,
        region: &FootprintRegion,
        no_alias: &dyn Fn(ValueId, ValueId) -> bool,
    ) -> bool {
        if self.is_unknown() {
            return true;
        }
        self.writes.iter().any(|w| w.overlaps(region, no_alias))
    }

    /// Does any write region of `self` overlap **any** of `regions`?
    ///
    /// The fact-invalidation form: a fact survives exactly when the write
    /// set is proved disjoint from every region the fact observes. An empty
    /// region list is a fact no write can invalidate (see
    /// [`fact_observed_regions`] on `NoAlias`), so it is never killed.
    ///
    /// Fail-closed: an unknown footprint kills regardless of the list.
    pub fn kills_any_region(
        &self,
        regions: &[FootprintRegion],
        no_alias: &dyn Fn(ValueId, ValueId) -> bool,
    ) -> bool {
        if self.is_unknown() {
            return true;
        }
        regions
            .iter()
            .any(|r| self.writes.iter().any(|w| w.overlaps(r, no_alias)))
    }

    /// The union of two footprints (the per-function aggregate). Unknown
    /// wins: one uncomputed instruction makes the whole aggregate unknown.
    pub fn union(&self, other: &Self) -> Self {
        if self.is_unknown() || other.is_unknown() {
            return Self::unknown();
        }
        Self::known(
            self.reads.union(&other.reads).cloned().collect(),
            self.writes.union(&other.writes).cloned().collect(),
            self.epoch.max(other.epoch),
        )
    }

    /// Widen to the unknown footprint (the only legal "widening": a
    /// producer that discovers it cannot prove a region must forget the
    /// whole footprint, not narrow it).
    pub fn widen_to_unknown(&mut self) {
        self.reads.clear();
        self.writes.clear();
        self.complete = false;
    }
}

/// The per-instruction footprint table a producer emits and the
/// independent verifier re-derives (DORADD Phase 1).
///
/// `BTreeMap`-keyed, so iteration and encoding are deterministic and the
/// canonical bytes never depend on producer emission order.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct FootprintTable {
    /// Instruction → its footprint. An absent entry means "not computed",
    /// which every consumer treats exactly like [`Footprint::unknown`].
    pub entries: BTreeMap<InstId, Footprint>,
}

impl FootprintTable {
    /// An empty table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record the footprint of `inst`.
    pub fn insert(&mut self, inst: InstId, fp: Footprint) {
        self.entries.insert(inst, fp);
    }

    /// The footprint of `inst`, if the producer computed one.
    pub fn get(&self, inst: InstId) -> Option<&Footprint> {
        self.entries.get(&inst)
    }

    /// Iterate in instruction order (deterministic).
    pub fn iter(&self) -> impl Iterator<Item = (InstId, &Footprint)> {
        self.entries.iter().map(|(i, f)| (*i, f))
    }

    /// The per-function aggregate footprint: the union over every
    /// instruction, unknown if any instruction's is unknown.
    pub fn aggregate(&self) -> Footprint {
        let mut agg = Footprint::pure(0);
        for (_, fp) in self.iter() {
            agg = agg.union(fp);
        }
        agg
    }
}

/// Why a footprint (table) was refused. Every variant means "the
/// footprint proves nothing" — none of them is a warning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FootprintError {
    /// A `complete` footprint contains a `Top` region: contradictory —
    /// either it is unknown or its regions are explicit.
    KnownContainsTop { inst: InstId },
    /// A lease interval's endpoints are inverted (`start > end`).
    InvertedInterval { inst: InstId, start: u64, end: u64 },
    /// An element interval's endpoints are inverted (`lo > hi`).
    InvertedElems { inst: InstId, lo: u64, hi: u64 },
    /// The claimed footprint does not equal the independent re-derivation.
    Mismatch {
        inst: InstId,
        claimed: Box<Footprint>,
        rederived: Box<Footprint>,
    },
    /// The claimed footprint is *wider* than the derivation proves: a lazy
    /// producer that tops everything out would be sound but useless, and
    /// one that narrows a region would be unsound — both are refused so
    /// the table means exactly what the rules produce.
    Widened { inst: InstId },
    /// The footprint's epoch is not the epoch it is checked against.
    StaleEpoch {
        inst: InstId,
        claimed: u64,
        expected: u64,
    },
    /// A dynamic property key was claimed as a static key set.
    DynamicKeyClaimedStatic { inst: InstId },
    /// An overflow-safe interval constructor overflowed.
    IntervalOverflow { inst: InstId, start: u64, len: u64 },
}

impl std::fmt::Display for FootprintError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FootprintError::KnownContainsTop { inst } => {
                write!(f, "inst {:?}: complete footprint contains Top", inst)
            }
            FootprintError::InvertedInterval { inst, start, end } => write!(
                f,
                "inst {:?}: lease interval endpoints inverted ({} > {})",
                inst, start, end
            ),
            FootprintError::InvertedElems { inst, lo, hi } => write!(
                f,
                "inst {:?}: element interval endpoints inverted ({} > {})",
                inst, lo, hi
            ),
            FootprintError::Mismatch { inst, .. } => {
                write!(f, "inst {:?}: footprint does not match re-derivation", inst)
            }
            FootprintError::Widened { inst } => write!(
                f,
                "inst {:?}: footprint is wider than the derivation proves",
                inst
            ),
            FootprintError::StaleEpoch {
                inst,
                claimed,
                expected,
            } => write!(
                f,
                "inst {:?}: footprint epoch {} is not the expected {}",
                inst, claimed, expected
            ),
            FootprintError::DynamicKeyClaimedStatic { inst } => {
                write!(f, "inst {:?}: dynamic key claimed as a static key set", inst)
            }
            FootprintError::IntervalOverflow { inst, start, len } => write!(
                f,
                "inst {:?}: lease interval {} + {} overflows",
                inst, start, len
            ),
        }
    }
}

impl std::error::Error for FootprintError {}

/// Structural well-formedness of one footprint entry (shared by the
/// producer's self-check and the verifier).
pub fn check_footprint_well_formed(inst: InstId, fp: &Footprint) -> Result<(), FootprintError> {
    if fp.is_unknown() {
        // The unknown footprint carries no regions to check.
        return Ok(());
    }
    for r in fp.reads.iter().chain(fp.writes.iter()) {
        match r {
            FootprintRegion::Top => return Err(FootprintError::KnownContainsTop { inst }),
            FootprintRegion::Lease(i) => {
                if i.start > i.end {
                    return Err(FootprintError::InvertedInterval {
                        inst,
                        start: i.start,
                        end: i.end,
                    });
                }
            }
            FootprintRegion::Elems { lo, hi, .. } => {
                if lo > hi {
                    return Err(FootprintError::InvertedElems { inst, lo: *lo, hi: *hi });
                }
            }
            _ => {}
        }
    }
    Ok(())
}

// =====================================================================
// DORADD Phase 1a — the summary-level footprint producer / verifier
// =====================================================================

/// Does the admitted fact set establish `region`?
///
/// The licensing predicate the producer applies before it emits anything.
/// A region is emitted only when the facts that make it true are
/// admitted; every region the facts do not cover answers `false`.
///
/// The rule set is the *established-facts* subset of the instruction-level
/// producer (`ir::pcssa::memory::derive_footprint`), restricted to what a
/// summary can see without the IR:
///
/// * a byte interval or element interval of a backing lease needs the base
///   to be non-null **and** its lease proven stable, plus well-formed
///   endpoints (the element size is not visible here — no `TypedArrayKind`
///   op — so the extent stays the caller's declaration);
/// * lease metadata and a fixed field slot need a non-null base;
/// * one **static** property key needs an admitted own-data-property fact
///   for exactly that key;
/// * the **whole** property set needs a *dynamic* key. A static-key fact
///   never licenses `PropsAll`, and a dynamic-key fact never licenses a
///   single `Prop` — that is the narrowed claim the fail-closed rule
///   exists to stop;
/// * `Top` is never established: a complete footprint never carries it.
pub fn facts_establish_region(facts: &[Fact], region: &FootprintRegion) -> bool {
    use FootprintRegion::*;
    let admits = |pred: &dyn Fn(&Fact) -> bool| facts.iter().any(|f| pred(f));
    match region {
        Top => false,
        Lease(i) => {
            admits(&|f| matches!(f, Fact::NonNull(v) if *v == i.base))
                && admits(&|f| matches!(f, Fact::StableBacking(v) if *v == i.base))
                && i.start <= i.end
        }
        Elems { base, lo, hi } => {
            admits(&|f| matches!(f, Fact::NonNull(v) if *v == *base))
                && admits(&|f| matches!(f, Fact::StableBacking(v) if *v == *base))
                && lo <= hi
        }
        LeaseMeta { base } | Field { base, .. } => {
            admits(&|f| matches!(f, Fact::NonNull(v) if *v == *base))
        }
        Prop { base, key } => admits(&|f| {
            matches!(f, Fact::OwnDataProperty(v, pk)
                if *v == *base && matches!(pk, PropertyKey::Static(k) if *k == *key))
        }),
        PropsAll { base } => admits(&|f| {
            matches!(f, Fact::OwnDataProperty(v, pk)
                if *v == *base && matches!(pk, PropertyKey::Dynamic))
        }),
    }
}

/// The read regions the admitted facts name on their own, with no
/// declaration from the caller: the property slots an own-data-property
/// fact observes and the lease metadata a stable-backing fact observes.
///
/// This is a *read half only*. A fact set can never prove that a function
/// writes nothing, so these regions are never a complete footprint on
/// their own — the caller passes them as the declared read set of
/// [`emit_declared_footprint`], which is what makes the claim complete.
pub fn fact_named_read_regions(facts: &[Fact]) -> BTreeSet<FootprintRegion> {
    let mut reads = BTreeSet::new();
    for f in facts {
        match f {
            Fact::OwnDataProperty(v, PropertyKey::Static(k)) => {
                reads.insert(FootprintRegion::Prop { base: *v, key: *k });
            }
            Fact::OwnDataProperty(v, PropertyKey::Dynamic) => {
                reads.insert(FootprintRegion::PropsAll { base: *v });
            }
            // Observing the lease metadata is what keeps `StableBacking`
            // alive: a detach or resize between def and use invalidates it.
            Fact::StableBacking(v) => {
                reads.insert(FootprintRegion::LeaseMeta { base: *v });
            }
            _ => {}
        }
    }
    reads
}

/// The write-side dual of [`fact_named_read_regions`]: the memory regions
/// a *write* must touch to invalidate `fact` (DORADD Phase 1b).
///
/// `None` for every family the footprint relation does not decide — those
/// keep the Phase-0 coarse rules, because the footprint is not a narrower
/// answer for them (and for `MemoryDependenceFree` the effect at the fact's
/// own subject contradicting it must stay a kill).
///
/// The two decided families, and why the region sets are what they are:
///
/// * `StableBacking(v)` — the backing's **lifetime**, and nothing else. A
///   detach / resize / free surfaces as a lease-metadata write, an element
///   store can grow the elements, and a property write can be a `length`
///   write; all three overlap [`FootprintRegion::LeaseMeta`]. A write to the
///   lease's *data bytes* cannot detach or resize anything, so it is proved
///   disjoint from the metadata region — the admission win. A write rooted
///   at a different base overlaps unless an admitted `NoAlias` proves the
///   bases distinct.
/// * `NoAlias(a, b)` — the **empty** set. Object identity is immutable in
///   SSA: `a` and `b` keep denoting the objects their unique definitions
///   produced, and two distinct objects never merge, so *no* memory write
///   can invalidate a non-alias pair. Only an unknown write footprint kills
///   it, and an unknown footprint never reaches this relation (the consumer
///   falls back to the Phase-0 unknown-call rule). This is the same answer
///   [`crate::ir::pcssa::memory::footprint_kills_fact`] gives, so the
///   validity checker and the measured refusal relation cannot disagree.
pub fn fact_observed_regions(fact: &Fact) -> Option<Vec<FootprintRegion>> {
    match fact {
        Fact::StableBacking(v) => Some(vec![FootprintRegion::LeaseMeta { base: *v }]),
        Fact::NoAlias(..) => Some(Vec::new()),
        _ => None,
    }
}

/// The producer: the footprint an effect summary may carry, built from a
/// declared access inventory and the *established facts* only.
///
/// Every declared region must be licensed by [`facts_establish_region`];
/// a single unlicensed region widens the whole result to the unknown
/// footprint rather than dropping the region (the same fail-closed union
/// rule [`Footprint::union`] uses). An empty declaration is a complete
/// claim that the effect touches nothing, which is only sound when the
/// caller has proved it — so it is honoured, not second-guessed.
pub fn emit_declared_footprint(
    declared_reads: &[FootprintRegion],
    declared_writes: &[FootprintRegion],
    facts: &[Fact],
    epoch: u64,
) -> Footprint {
    let mut reads: BTreeSet<FootprintRegion> = BTreeSet::new();
    let mut writes: BTreeSet<FootprintRegion> = BTreeSet::new();
    for r in declared_reads.iter().chain(declared_writes.iter()) {
        if !facts_establish_region(facts, r) {
            return Footprint::unknown();
        }
    }
    for r in declared_reads {
        reads.insert(r.clone());
    }
    for w in declared_writes {
        writes.insert(w.clone());
    }
    Footprint::known(reads, writes, epoch)
}

/// Why a summary-level footprint claim was refused. Every variant means
/// "the claim proves nothing" — none of them is a warning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SummaryFootprintError {
    /// The claim is not structurally well-formed.
    Malformed(FootprintError),
    /// The claim is stamped with an epoch other than the one it is
    /// checked against: the region arithmetic was derived from a world
    /// that no longer holds.
    StaleEpoch { claimed: u64, expected: u64 },
    /// The claim carries a region the admitted facts do not establish —
    /// a forged or narrowed claim.
    UnlicensedRegion { region: FootprintRegion },
    /// The claim is not what an independent re-derivation produces.
    Mismatch {
        claimed: Box<Footprint>,
        rederived: Box<Footprint>,
    },
}

impl std::fmt::Display for SummaryFootprintError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SummaryFootprintError::Malformed(e) => write!(f, "malformed footprint: {}", e),
            SummaryFootprintError::StaleEpoch { claimed, expected } => write!(
                f,
                "footprint epoch {} is not the expected {}",
                claimed, expected
            ),
            SummaryFootprintError::UnlicensedRegion { region } => {
                write!(f, "region {:?} is not established by the admitted facts", region)
            }
            SummaryFootprintError::Mismatch { .. } => {
                write!(f, "footprint does not match the independent re-derivation")
            }
        }
    }
}

impl std::error::Error for SummaryFootprintError {}

/// The independent verifier (BASELINE finding F3): re-derive the
/// footprint claim with its **own** implementation of the licensing rule
/// and require exact equality.
///
/// The re-derivation folds the facts in the opposite direction from the
/// producer: it first collects the licensed bases, the licensed static
/// keys per base and the dynamic-key bases in one pass, then checks every
/// claimed region against those sets in a second pass. It shares no code
/// with [`facts_establish_region`], so a bug in the producer's scan cannot
/// hide behind the same bug in the checker.
///
/// Refusals:
///
/// * a structurally malformed claim (`Top` inside a complete footprint,
///   inverted interval endpoints);
/// * an epoch other than `expected_epoch`;
/// * a region the facts do not establish (forged or narrowed);
/// * any disagreement with the re-derivation. That last clause is
///   defensive depth: the re-derivation is run over the claim's own
///   regions, so it fires only if the two independent implementations of
///   the licensing rule ever diverge — which is exactly the bug an
///   independent checker exists to catch.
///
/// The **unknown** footprint is always admissible: fail-closed is free,
/// and refusing it would punish a producer for being honest.
pub fn verify_summary_footprint(
    fp: &Footprint,
    facts: &[Fact],
    expected_epoch: u64,
) -> Result<(), SummaryFootprintError> {
    if fp.is_unknown() {
        return Ok(());
    }
    // The summary level has no instruction id; the shared structural check
    // is run with the sentinel and its diagnostics are wrapped, never
    // re-interpreted.
    check_footprint_well_formed(InstId(0), fp).map_err(SummaryFootprintError::Malformed)?;
    if fp.epoch != expected_epoch {
        return Err(SummaryFootprintError::StaleEpoch {
            claimed: fp.epoch,
            expected: expected_epoch,
        });
    }

    // ---- the independent re-derivation (opposite fold direction) ----
    let mut non_null: BTreeSet<ValueId> = BTreeSet::new();
    let mut stable: BTreeSet<ValueId> = BTreeSet::new();
    let mut static_keys: BTreeSet<(ValueId, u32)> = BTreeSet::new();
    let mut dynamic_bases: BTreeSet<ValueId> = BTreeSet::new();
    for fact in facts {
        match fact {
            Fact::NonNull(v) => {
                non_null.insert(*v);
            }
            Fact::StableBacking(v) => {
                stable.insert(*v);
            }
            Fact::OwnDataProperty(v, PropertyKey::Static(k)) => {
                static_keys.insert((*v, *k));
            }
            Fact::OwnDataProperty(v, PropertyKey::Dynamic) => {
                dynamic_bases.insert(*v);
            }
            _ => {}
        }
    }
    let licensed = |region: &FootprintRegion| -> bool {
        match region {
            FootprintRegion::Top => false,
            FootprintRegion::Lease(i) => {
                non_null.contains(&i.base) && stable.contains(&i.base) && i.start <= i.end
            }
            FootprintRegion::Elems { base, lo, hi } => {
                non_null.contains(base) && stable.contains(base) && lo <= hi
            }
            FootprintRegion::LeaseMeta { base } | FootprintRegion::Field { base, .. } => {
                non_null.contains(base)
            }
            FootprintRegion::Prop { base, key } => static_keys.contains(&(*base, *key)),
            FootprintRegion::PropsAll { base } => dynamic_bases.contains(base),
        }
    };

    for region in fp.reads.iter().chain(fp.writes.iter()) {
        if !licensed(region) {
            return Err(SummaryFootprintError::UnlicensedRegion {
                region: region.clone(),
            });
        }
    }
    let rederived = emit_declared_footprint(
        &fp.reads.iter().cloned().collect::<Vec<_>>(),
        &fp.writes.iter().cloned().collect::<Vec<_>>(),
        facts,
        fp.epoch,
    );
    if rederived != *fp {
        return Err(SummaryFootprintError::Mismatch {
            claimed: Box::new(fp.clone()),
            rederived: Box::new(rederived),
        });
    }
    Ok(())
}

// MemorySSA overlay — pre-allocated Braun-style phis (fixes legacy memory_ssa.rs join gap).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct MemDefId(pub u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct MemUseId(pub u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct MemPhiId(pub u32);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemDefKind { Store, Phi(MemPhiId), Entry }
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryDef { pub id: MemDefId, pub inst: Option<InstId>, pub loc: Location, pub kind: MemDefKind }
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryUse { pub id: MemUseId, pub def: MemDefId, pub loc: Location }
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryPhi { pub id: MemPhiId, pub block: BlockId, pub operands: BTreeMap<EdgeId, MemDefId> }

#[derive(Debug, Clone, Default)]
pub struct MemorySsa {
    pub defs: Vec<MemoryDef>,
    pub uses: Vec<MemoryUse>,
    pub phis: HashMap<MemPhiId, MemoryPhi>,
    pub reaching: HashMap<(BlockId, Location), MemDefId>,
    next_def: u32, next_use: u32, next_phi: u32,
}
impl MemorySsa {
    pub fn new() -> Self { Self::default() }
    pub fn alloc_def(&mut self, inst: Option<InstId>, loc: Location, kind: MemDefKind) -> MemDefId { let id = MemDefId(self.next_def); self.next_def += 1; self.defs.push(MemoryDef { id, inst, loc, kind }); id }
    pub fn alloc_use(&mut self, def: MemDefId, loc: Location) -> MemUseId { let id = MemUseId(self.next_use); self.next_use += 1; self.uses.push(MemoryUse { id, def, loc }); id }
    pub fn insert_phi(&mut self, block: BlockId, operands: BTreeMap<EdgeId, MemDefId>) -> MemDefId { let id = MemPhiId(self.next_phi); self.next_phi += 1; let d = self.alloc_def(None, Location::Top, MemDefKind::Phi(id)); self.phis.insert(id, MemoryPhi { id, block, operands }); d }
    pub fn set_reaching(&mut self, block: BlockId, loc: Location, def: MemDefId) { self.reaching.insert((block, loc), def); }
    pub fn reaching_def(&self, block: BlockId, loc: &Location) -> Option<MemDefId> { self.reaching.get(&(block, loc.clone())).copied() }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn location_cap_widens_to_top() { let mut s = LocationSet::new(); for i in 0..9 { s.insert(Location::Field(ValueId(0), i)); } assert!(s.is_top()); }
    #[test] fn commute_independent_reads_ok() { assert!(can_commute(&EffectSummary::pure(), &EffectSummary::pure())); }
    #[test] fn no_commute_across_may_throw() { let mut e = EffectSummary::pure(); e.may_throw = true; assert!(!can_commute(&e, &EffectSummary::pure())); }
    #[test] fn no_commute_write_read_hazard() { let mut w = EffectSummary::pure(); w.writes.insert(Location::Field(ValueId(1), 0)); let mut r = EffectSummary::pure(); r.reads.insert(Location::Field(ValueId(1), 0)); assert!(!can_commute(&w, &r)); assert!(!can_commute(&r, &w)); }
    #[test] fn no_commute_across_gc() { let mut a = EffectSummary::pure(); a.may_allocate = true; assert!(!can_commute(&a, &EffectSummary::pure())); }
    #[test] fn alias_top_conservative() { assert!(AliasClass::Top.may_alias(&AliasClass::Scalar(ValueId(1)))); assert!(!AliasClass::Property{base:ValueId(1),key:PropertyKey::Static(0)}.may_alias(&AliasClass::Property{base:ValueId(1),key:PropertyKey::Static(1)})); }
    #[test] fn dep_graph_transitive() { let mut g = DependencyGraph::new(); g.add_dependency(InstId(0), InstId(1)); g.add_dependency(InstId(1), InstId(2)); assert!(g.must_not_reorder_before(InstId(0), InstId(2))); assert!(!g.must_not_reorder_before(InstId(2), InstId(0))); }
    #[test] fn invalidate_only_mutable() { let locs = vec![Location::Scalar(ValueId(1)), Location::Globals, Location::BumpState]; let inv = invalidate_on_unknown_call(locs.iter()); assert_eq!(inv.len(), 2); }
    #[test] fn memory_ssa_phi_at_join() { let mut m = MemorySsa::new(); let d0 = m.alloc_def(None, Location::Field(ValueId(1),0), MemDefKind::Entry); let mut ops = BTreeMap::new(); ops.insert(EdgeId(0), d0); ops.insert(EdgeId(1), d0); let phi_def = m.insert_phi(BlockId(1), ops); m.set_reaching(BlockId(1), Location::Field(ValueId(1),0), phi_def); assert_eq!(m.reaching_def(BlockId(1), &Location::Field(ValueId(1),0)), Some(phi_def)); }
    #[test] fn conversion_is_observable() { let c = EffectSummary::conversion(); assert!(c.may_call_user_code && c.may_throw && c.reads.is_top()); }
    #[test] fn atomic_blocks_commute() { let mut a = EffectSummary::pure(); a.may_access_shared_memory = true; a.atomic_ordering = Some(AtomicOrdering::SeqCst); assert!(!can_commute(&a, &EffectSummary::pure())); }

    // ---- DORADD-footprint audit P0 bug 1: the missing W/W clause ----
    fn write_only(loc: Location) -> EffectSummary { let mut e = EffectSummary::pure(); e.writes.insert(loc); e }
    #[test] fn no_commute_write_write_same_field() {
        let w1 = write_only(Location::Field(ValueId(1), 0));
        let w2 = write_only(Location::Field(ValueId(1), 0));
        assert!(!can_commute(&w1, &w2), "two writes to one field must not commute");
        assert!(!can_commute(&w2, &w1), "the WAW hazard is symmetric");
    }
    #[test] fn no_commute_write_write_hierarchical_locations() {
        // AllFields(base) covers Field(base, key): writing every field and
        // then writing one field must keep its order.
        let all = write_only(Location::AllFields(ValueId(1)));
        let one = write_only(Location::Field(ValueId(1), 0));
        assert!(!can_commute(&all, &one));
        assert!(!can_commute(&one, &all));
        // AnyElements covers every Elements(base).
        let any = write_only(Location::AnyElements);
        let elems = write_only(Location::Elements(ValueId(2)));
        assert!(!can_commute(&any, &elems));
        assert!(!can_commute(&elems, &any));
    }
    #[test] fn no_commute_write_write_possibly_aliased_bases() {
        // Two different SSA bases may denote the same object; without a
        // witnessed NoAlias the writes must not commute.
        let a = write_only(Location::Elements(ValueId(1)));
        let b = write_only(Location::Elements(ValueId(2)));
        assert!(!can_commute(&a, &b));
        assert!(!can_commute(&b, &a));
    }
    #[test] fn write_write_commutes_only_when_proved_disjoint() {
        // Distinct fixed slots of one object, and distinct SSA scalars, are
        // proved disjoint — the precision the fail-closed rule keeps.
        let f0 = write_only(Location::Field(ValueId(1), 0));
        let f8 = write_only(Location::Field(ValueId(1), 8));
        assert!(can_commute(&f0, &f8));
        assert!(can_commute(&f8, &f0));
        let s1 = write_only(Location::Scalar(ValueId(1)));
        let s2 = write_only(Location::Scalar(ValueId(2)));
        assert!(can_commute(&s1, &s2));
    }

    // ---- DORADD-footprint audit P0 bug 2: LocationSet::intersects ----
    fn set(locs: &[Location]) -> LocationSet { let mut s = LocationSet::new(); for l in locs { s.insert(*l); } s }
    #[test] fn intersects_all_fields_covers_field() {
        assert!(set(&[Location::AllFields(ValueId(1))]).intersects(&set(&[Location::Field(ValueId(1), 0)])));
        assert!(set(&[Location::Field(ValueId(1), 0)]).intersects(&set(&[Location::AllFields(ValueId(1))])));
    }
    #[test] fn intersects_any_elements_covers_elements() {
        assert!(set(&[Location::AnyElements]).intersects(&set(&[Location::Elements(ValueId(1))])));
        assert!(set(&[Location::Elements(ValueId(1))]).intersects(&set(&[Location::AnyElements])));
    }
    #[test] fn intersects_different_bases_overlap_unproved() {
        // Different SSA values may alias: overlap unless proved disjoint.
        assert!(set(&[Location::Field(ValueId(1), 0)]).intersects(&set(&[Location::Field(ValueId(2), 0)])));
        assert!(set(&[Location::Elements(ValueId(1))]).intersects(&set(&[Location::Elements(ValueId(2))])));
        assert!(set(&[Location::AllFields(ValueId(1))]).intersects(&set(&[Location::AllFields(ValueId(2))])));
    }
    #[test] fn intersects_proved_disjoint_pairs_do_not() {
        // Distinct fixed slots of one base, distinct SSA scalars, and the
        // empty set are the only non-intersecting answers.
        assert!(!set(&[Location::Field(ValueId(1), 0)]).intersects(&set(&[Location::Field(ValueId(1), 8)])));
        assert!(!set(&[Location::Scalar(ValueId(1))]).intersects(&set(&[Location::Scalar(ValueId(2))])));
        assert!(!LocationSet::new().intersects(&LocationSet::new()));
        assert!(!set(&[Location::Field(ValueId(1), 0)]).intersects(&LocationSet::new()));
    }
    #[test] fn intersects_top_is_conservative_against_empty() {
        // An unknown footprint intersects everything, empty side included:
        // no caller may commute across it.
        assert!(LocationSet::top().intersects(&LocationSet::new()));
        assert!(LocationSet::new().intersects(&LocationSet::top()));
        assert!(set(&[Location::Top]).intersects(&LocationSet::new()));
    }
    #[test] fn location_overlaps_matches_set_semantics() {
        assert!(Location::AllFields(ValueId(1)).overlaps(&Location::Field(ValueId(1), 3)));
        assert!(Location::AnyElements.overlaps(&Location::Elements(ValueId(9))));
        assert!(Location::Field(ValueId(1), 0).overlaps(&Location::Field(ValueId(2), 0)));
        assert!(!Location::Field(ValueId(1), 0).overlaps(&Location::Field(ValueId(1), 8)));
        assert!(!Location::Scalar(ValueId(1)).overlaps(&Location::Scalar(ValueId(2))));
        assert!(Location::Scalar(ValueId(1)).overlaps(&Location::Scalar(ValueId(1))));
        assert!(!Location::Scalar(ValueId(1)).overlaps(&Location::Field(ValueId(1), 0)));
        assert!(Location::Top.overlaps(&Location::Scalar(ValueId(1))));
    }

    // ---- DORADD-footprint audit P0 bug 3: AliasClass::may_alias ----
    #[test] fn dynamic_key_aliases_every_key_of_the_same_base() {
        let dyn0 = AliasClass::Property { base: ValueId(1), key: PropertyKey::Dynamic };
        let stat0 = AliasClass::Property { base: ValueId(1), key: PropertyKey::Static(0) };
        let stat1 = AliasClass::Property { base: ValueId(1), key: PropertyKey::Static(1) };
        assert!(dyn0.may_alias(&stat0) && stat0.may_alias(&dyn0));
        assert!(dyn0.may_alias(&stat1) && stat1.may_alias(&dyn0));
        assert!(dyn0.may_alias(&dyn0));
        // A dynamic key may be an index: it aliases the element store too.
        let elems = AliasClass::Element { base: ValueId(1) };
        assert!(dyn0.may_alias(&elems) && elems.may_alias(&dyn0));
        // A static named field and the element store stay disjoint.
        assert!(!stat0.may_alias(&elems) && !elems.may_alias(&stat0));
    }
    #[test] fn different_bases_may_alias_without_a_witness() {
        let p1 = AliasClass::Property { base: ValueId(1), key: PropertyKey::Static(0) };
        let p2 = AliasClass::Property { base: ValueId(2), key: PropertyKey::Static(0) };
        assert!(p1.may_alias(&p2) && p2.may_alias(&p1));
        let e1 = AliasClass::Element { base: ValueId(1) };
        let e2 = AliasClass::Element { base: ValueId(2) };
        assert!(e1.may_alias(&e2) && e2.may_alias(&e1));
        // Property vs element across different bases: same object possible.
        assert!(p1.may_alias(&e2) && e2.may_alias(&p1));
    }
    #[test] fn alias_class_proved_disjoint_cases_are_kept() {
        let s0 = AliasClass::Property { base: ValueId(1), key: PropertyKey::Static(0) };
        let s1 = AliasClass::Property { base: ValueId(1), key: PropertyKey::Static(1) };
        assert!(!s0.may_alias(&s1));
        assert!(AliasClass::Element { base: ValueId(1) }.may_alias(&AliasClass::Element { base: ValueId(1) }));
        // Scalars: same value aliases, distinct values never do, and a
        // scalar is not a heap location.
        assert!(AliasClass::Scalar(ValueId(1)).may_alias(&AliasClass::Scalar(ValueId(1))));
        assert!(!AliasClass::Scalar(ValueId(1)).may_alias(&AliasClass::Scalar(ValueId(2))));
        assert!(!AliasClass::Scalar(ValueId(1)).may_alias(&s0));
        assert!(!s0.may_alias(&AliasClass::Scalar(ValueId(1))));
    }

    // ---- DORADD Phase 1: the explicit footprint schema ----
    use super::{
        check_footprint_well_formed, Footprint, FootprintError, FootprintRegion, FootprintTable,
        LeaseInterval,
    };

    fn never_alias(_a: ValueId, _b: ValueId) -> bool {
        false
    }

    fn lease(base: u32, start: u64, len: u64) -> FootprintRegion {
        FootprintRegion::Lease(LeaseInterval::new(ValueId(base), start, len).expect("no overflow"))
    }

    fn elems(base: u32, lo: u64, hi: u64) -> FootprintRegion {
        FootprintRegion::Elems { base: ValueId(base), lo, hi }
    }

    #[test] fn lease_interval_is_overflow_safe() {
        // A representable interval.
        let i = LeaseInterval::new(ValueId(1), 8, 8).expect("8+8 fits");
        assert_eq!((i.start, i.end), (8, 16));
        assert_eq!(i.len(), 8);
        assert!(i.contains(8) && i.contains(15) && !i.contains(16));
        // An overflowing length has no representable end: refused, never wrapped.
        assert!(LeaseInterval::new(ValueId(1), u64::MAX, 1).is_none());
        assert!(LeaseInterval::new(ValueId(1), u64::MAX - 4, 8).is_none());
        // The largest representable interval still works.
        let max = LeaseInterval::new(ValueId(1), 0, u64::MAX).expect("0+MAX fits");
        assert_eq!(max.end, u64::MAX);
    }

    #[test] fn lease_intervals_are_half_open_disjoint() {
        let a = LeaseInterval::new(ValueId(1), 0, 8).unwrap();
        let b = LeaseInterval::new(ValueId(1), 8, 8).unwrap();
        let c = LeaseInterval::new(ValueId(1), 4, 8).unwrap();
        // Touching endpoints share no byte.
        assert!(a.is_disjoint(&b) && b.is_disjoint(&a));
        // Overlapping interiors are not disjoint.
        assert!(!a.is_disjoint(&c) && !c.is_disjoint(&a));
        // The hull covers both: [0,8) ∪ [4,12) = [0,12).
        assert_eq!(a.hull(&c), LeaseInterval::new(ValueId(1), 0, 12).unwrap());
    }

    #[test] fn footprint_regions_same_base_disjoint_intervals_are_proved_disjoint() {
        let a = lease(1, 0, 8);
        let b = lease(1, 16, 8);
        assert!(a.is_disjoint(&b, &never_alias));
        assert!(b.is_disjoint(&a, &never_alias));
        // Overlapping intervals of one base overlap.
        let c = lease(1, 4, 8);
        assert!(!a.is_disjoint(&c, &never_alias));
        // Element intervals: same rule, element units.
        assert!(elems(1, 0, 4).is_disjoint(&elems(1, 4, 8), &never_alias));
        assert!(!elems(1, 0, 4).is_disjoint(&elems(1, 3, 8), &never_alias));
        // Distinct fixed field offsets and distinct static keys of one base.
        let f0 = FootprintRegion::Field { base: ValueId(1), offset: 0 };
        let f8 = FootprintRegion::Field { base: ValueId(1), offset: 8 };
        assert!(f0.is_disjoint(&f8, &never_alias));
        let p0 = FootprintRegion::Prop { base: ValueId(1), key: 0 };
        let p1 = FootprintRegion::Prop { base: ValueId(1), key: 1 };
        assert!(p0.is_disjoint(&p1, &never_alias));
    }

    #[test] fn footprint_regions_lease_bytes_do_not_touch_the_lease_metadata() {
        // The DORADD admission rule: a write to the lease's data bytes
        // cannot detach/resize the backing, so it is disjoint from the
        // metadata region — `StableBacking` survives an element store.
        let bytes = lease(1, 0, 64);
        let meta = FootprintRegion::LeaseMeta { base: ValueId(1) };
        assert!(bytes.is_disjoint(&meta, &never_alias));
        assert!(meta.is_disjoint(&bytes, &never_alias));
        // But a JS array's element store can grow the length: Elems and the
        // metadata of one base overlap.
        assert!(!elems(1, 0, 4).is_disjoint(&meta, &never_alias));
        // A property write can be a `length` write: it touches the metadata.
        let props = FootprintRegion::PropsAll { base: ValueId(1) };
        assert!(!props.is_disjoint(&meta, &never_alias));
        assert!(!FootprintRegion::Prop { base: ValueId(1), key: 3 }.is_disjoint(&meta, &never_alias));
    }

    #[test] fn footprint_regions_different_bases_need_a_witness() {
        let a = lease(1, 0, 8);
        let b = lease(2, 0, 8);
        // Without a witness, two different SSA values may denote one object.
        assert!(!a.is_disjoint(&b, &never_alias));
        // With one, they are proved distinct.
        assert!(a.is_disjoint(&b, &|x, y| x == ValueId(1) && y == ValueId(2)));
        // A dynamic key covers every key and the element store of its base.
        let dyn_key = FootprintRegion::PropsAll { base: ValueId(1) };
        assert!(!dyn_key.is_disjoint(&FootprintRegion::Prop { base: ValueId(1), key: 9 }, &never_alias));
        assert!(!dyn_key.is_disjoint(&elems(1, 0, 4), &never_alias));
        // A field slot and a property key of one base cannot be equated
        // without the shape's key→offset map: fail closed.
        assert!(!FootprintRegion::Field { base: ValueId(1), offset: 8 }
            .is_disjoint(&FootprintRegion::Prop { base: ValueId(1), key: 0 }, &never_alias));
        // Top overlaps everything.
        assert!(!FootprintRegion::Top.is_disjoint(&a, &never_alias));
        assert!(!a.is_disjoint(&FootprintRegion::Top, &never_alias));
    }

    #[test] fn footprint_unknown_is_the_fail_closed_default() {
        let u = Footprint::unknown();
        assert!(u.is_unknown());
        // An unknown footprint kills every read, even a pure one.
        let pure = Footprint::pure(7);
        assert!(!pure.is_unknown());
        assert!(u.write_kills_read(&pure, &never_alias));
        assert!(pure.write_kills_read(&u, &never_alias));
        // A pure footprint kills nothing.
        assert!(!pure.write_kills_read(&pure, &never_alias));
        // The default is unknown, so an effect summary without a computed
        // footprint behaves exactly as before this type existed.
        assert!(Footprint::default().is_unknown());
    }

    #[test] fn footprint_write_kills_read_is_interval_precise() {
        let epoch = 3u64;
        let mut w = BTreeSet::new();
        w.insert(lease(1, 0, 8));
        let writer = Footprint::known(BTreeSet::new(), w, epoch);
        // A read of a disjoint interval of the same lease survives.
        let mut r = BTreeSet::new();
        r.insert(lease(1, 16, 8));
        let far_reader = Footprint::known(r, BTreeSet::new(), epoch);
        assert!(!writer.write_kills_read(&far_reader, &never_alias));
        // A read of the same interval is killed.
        let mut r2 = BTreeSet::new();
        r2.insert(lease(1, 0, 8));
        let near_reader = Footprint::known(r2, BTreeSet::new(), epoch);
        assert!(writer.write_kills_read(&near_reader, &never_alias));
        // A read of the lease *metadata* survives a data-byte write.
        let mut r3 = BTreeSet::new();
        r3.insert(FootprintRegion::LeaseMeta { base: ValueId(1) });
        let meta_reader = Footprint::known(r3, BTreeSet::new(), epoch);
        assert!(!writer.write_kills_read(&meta_reader, &never_alias));
        // A read through a different base is killed without a witness and
        // survives with one.
        let mut r4 = BTreeSet::new();
        r4.insert(lease(2, 0, 8));
        let other_reader = Footprint::known(r4, BTreeSet::new(), epoch);
        assert!(writer.write_kills_read(&other_reader, &never_alias));
        assert!(!writer.write_kills_read(&other_reader, &|x, y| x == ValueId(1) && y == ValueId(2)));
    }

    #[test] fn footprint_union_and_table_aggregate() {
        let epoch = 5u64;
        let mut w1 = BTreeSet::new();
        w1.insert(lease(1, 0, 8));
        let a = Footprint::known(BTreeSet::new(), w1, epoch);
        let b = Footprint::pure(epoch);
        let u = a.union(&b);
        assert_eq!(u.writes.len(), 1);
        assert_eq!(u.epoch, epoch);
        // One unknown instruction makes the aggregate unknown.
        let mut table = FootprintTable::new();
        table.insert(InstId(0), a);
        table.insert(InstId(1), b);
        assert!(!table.aggregate().is_unknown());
        table.insert(InstId(2), Footprint::unknown());
        assert!(table.aggregate().is_unknown());
        assert!(table.get(InstId(9)).is_none());
    }

    #[test] fn footprint_region_covers_is_the_coarse_to_fine_order() {
        // A wider interval covers a narrower one of the same base.
        let wide = lease(1, 0, 128);
        let narrow = lease(1, 8, 8);
        assert!(wide.covers(&narrow));
        assert!(!narrow.covers(&wide));
        // The whole-object region covers every region of that base.
        let all = FootprintRegion::PropsAll { base: ValueId(1) };
        assert!(all.covers(&narrow));
        assert!(all.covers(&FootprintRegion::LeaseMeta { base: ValueId(1) }));
        assert!(all.covers(&elems(1, 0, 4)));
        // ... and nothing of another base.
        assert!(!all.covers(&lease(2, 0, 8)));
        // Top covers nothing checkable.
        assert!(!FootprintRegion::Top.covers(&narrow));
        // Distinct fixed slots cover only themselves.
        let f0 = FootprintRegion::Field { base: ValueId(1), offset: 0 };
        let f8 = FootprintRegion::Field { base: ValueId(1), offset: 8 };
        assert!(f0.covers(&f0));
        assert!(!f0.covers(&f8));
    }

    #[test] fn footprint_well_formedness_is_checked() {
        // A complete footprint carrying Top is contradictory.
        let mut bad = BTreeSet::new();
        bad.insert(FootprintRegion::Top);
        let fp = Footprint::known(bad, BTreeSet::new(), 0);
        assert_eq!(
            check_footprint_well_formed(InstId(3), &fp),
            Err(FootprintError::KnownContainsTop { inst: InstId(3) })
        );
        // Inverted endpoints are malformed.
        let mut inverted = BTreeSet::new();
        inverted.insert(FootprintRegion::Lease(LeaseInterval {
            base: ValueId(1),
            start: 16,
            end: 8,
        }));
        let fp2 = Footprint::known(BTreeSet::new(), inverted, 0);
        assert_eq!(
            check_footprint_well_formed(InstId(4), &fp2),
            Err(FootprintError::InvertedInterval {
                inst: InstId(4),
                start: 16,
                end: 8
            })
        );
        // The unknown footprint is always well-formed (it carries nothing).
        assert_eq!(check_footprint_well_formed(InstId(5), &Footprint::unknown()), Ok(()));
    }

    // ---- DORADD Phase 1a: the summary-level producer / verifier ----
    use super::{
        emit_declared_footprint, fact_named_read_regions, facts_establish_region,
        verify_summary_footprint, SummaryFootprintError,
    };
    use crate::ir::facts::grammar::Fact;

    fn prop_facts() -> Vec<Fact> {
        vec![
            Fact::NonNull(ValueId(1)),
            Fact::OwnDataProperty(ValueId(1), super::PropertyKey::Static(4)),
        ]
    }

    #[test] fn effect_summary_defaults_to_the_unknown_footprint() {
        let e = EffectSummary::pure();
        assert!(e.footprint.is_unknown());
        assert!(!e.has_known_footprint());
        // The default is fail-closed: it overlaps everything.
        let mut reads = BTreeSet::new();
        reads.insert(FootprintRegion::LeaseMeta { base: ValueId(9) });
        let other = Footprint::known(reads, BTreeSet::new(), 0);
        assert!(e.footprint.write_kills_read(&other, &|_, _| false));
    }

    #[test] fn with_footprint_attaches_a_computed_one() {
        let fp = Footprint::pure(3);
        let e = EffectSummary::pure().with_footprint(fp.clone());
        assert!(e.has_known_footprint());
        assert_eq!(e.footprint, fp);
    }

    #[test] fn a_static_key_fact_licenses_only_that_key() {
        let facts = prop_facts();
        assert!(facts_establish_region(
            &facts,
            &FootprintRegion::Prop { base: ValueId(1), key: 4 }
        ));
        // A different key of the same base is not established.
        assert!(!facts_establish_region(
            &facts,
            &FootprintRegion::Prop { base: ValueId(1), key: 5 }
        ));
        // Nor is the whole property set: that needs a dynamic key.
        assert!(!facts_establish_region(
            &facts,
            &FootprintRegion::PropsAll { base: ValueId(1) }
        ));
        // Top is never established.
        assert!(!facts_establish_region(&facts, &FootprintRegion::Top));
    }

    #[test] fn a_dynamic_key_fact_licenses_the_whole_set_and_no_single_key() {
        let facts = vec![
            Fact::NonNull(ValueId(2)),
            Fact::OwnDataProperty(ValueId(2), super::PropertyKey::Dynamic),
        ];
        assert!(facts_establish_region(
            &facts,
            &FootprintRegion::PropsAll { base: ValueId(2) }
        ));
        assert!(!facts_establish_region(
            &facts,
            &FootprintRegion::Prop { base: ValueId(2), key: 0 }
        ));
    }

    #[test] fn a_lease_interval_needs_non_null_and_stable_backing() {
        let iv = LeaseInterval { base: ValueId(3), start: 0, end: 64 };
        let region = FootprintRegion::Lease(iv);
        // Non-null alone is not enough: the lease could move.
        assert!(!facts_establish_region(&[Fact::NonNull(ValueId(3))], &region));
        // Stable backing alone is not enough either.
        assert!(!facts_establish_region(&[Fact::StableBacking(ValueId(3))], &region));
        assert!(facts_establish_region(
            &[Fact::NonNull(ValueId(3)), Fact::StableBacking(ValueId(3))],
            &region
        ));
        // An inverted interval is never established, whatever the facts.
        let bad = FootprintRegion::Lease(LeaseInterval { base: ValueId(3), start: 64, end: 0 });
        assert!(!facts_establish_region(
            &[Fact::NonNull(ValueId(3)), Fact::StableBacking(ValueId(3))],
            &bad
        ));
    }

    #[test] fn fact_named_read_regions_are_the_read_half_only() {
        let facts = vec![
            Fact::OwnDataProperty(ValueId(1), super::PropertyKey::Static(4)),
            Fact::StableBacking(ValueId(5)),
        ];
        let named = fact_named_read_regions(&facts);
        assert!(named.contains(&FootprintRegion::Prop { base: ValueId(1), key: 4 }));
        assert!(named.contains(&FootprintRegion::LeaseMeta { base: ValueId(5) }));
        // No write region is ever named: a fact set cannot prove a write.
        let fp = Footprint::known(named, BTreeSet::new(), 0);
        assert!(fp.writes.is_empty());
    }

    #[test] fn the_producer_fails_closed_on_one_unlicensed_region() {
        let facts = prop_facts();
        let ok = emit_declared_footprint(
            &[FootprintRegion::Prop { base: ValueId(1), key: 4 }],
            &[],
            &facts,
            7,
        );
        assert!(!ok.is_unknown());
        assert_eq!(verify_summary_footprint(&ok, &facts, 7), Ok(()));
        // One unlicensed region widens the whole claim, it does not drop it.
        let bad = emit_declared_footprint(
            &[
                FootprintRegion::Prop { base: ValueId(1), key: 4 },
                FootprintRegion::Prop { base: ValueId(1), key: 9 },
            ],
            &[],
            &facts,
            7,
        );
        assert!(bad.is_unknown());
    }

    #[test] fn an_empty_declaration_is_a_complete_pure_claim() {
        let facts = prop_facts();
        let fp = emit_declared_footprint(&[], &[], &facts, 7);
        assert!(!fp.is_unknown());
        assert!(fp.reads.is_empty() && fp.writes.is_empty());
        assert_eq!(verify_summary_footprint(&fp, &facts, 7), Ok(()));
    }

    #[test] fn the_verifier_admits_the_unknown_footprint_for_free() {
        // Fail-closed is free: an honest producer is never punished.
        assert_eq!(verify_summary_footprint(&Footprint::unknown(), &[], 0), Ok(()));
    }

    #[test] fn the_verifier_refuses_a_forged_region() {
        let facts = prop_facts();
        // A region the facts do not establish, wrapped in a complete claim.
        let mut reads = BTreeSet::new();
        reads.insert(FootprintRegion::Prop { base: ValueId(1), key: 99 });
        let forged = Footprint::known(reads, BTreeSet::new(), 7);
        assert_eq!(
            verify_summary_footprint(&forged, &facts, 7),
            Err(SummaryFootprintError::UnlicensedRegion {
                region: FootprintRegion::Prop { base: ValueId(1), key: 99 }
            })
        );
    }

    #[test] fn the_verifier_refuses_a_stale_epoch() {
        let facts = prop_facts();
        let fp = emit_declared_footprint(
            &[FootprintRegion::Prop { base: ValueId(1), key: 4 }],
            &[],
            &facts,
            3,
        );
        assert_eq!(
            verify_summary_footprint(&fp, &facts, 7),
            Err(SummaryFootprintError::StaleEpoch { claimed: 3, expected: 7 })
        );
    }

    #[test] fn the_verifier_refuses_a_malformed_complete_claim() {
        let facts = vec![Fact::NonNull(ValueId(1)), Fact::StableBacking(ValueId(1))];
        let mut writes = BTreeSet::new();
        writes.insert(FootprintRegion::Lease(LeaseInterval {
            base: ValueId(1),
            start: 64,
            end: 0,
        }));
        let bad = Footprint::known(BTreeSet::new(), writes, 7);
        assert!(matches!(
            verify_summary_footprint(&bad, &facts, 7),
            Err(SummaryFootprintError::Malformed(_))
        ));
    }

    #[test] fn producer_and_verifier_agree_on_every_licensed_shape() {
        let facts = vec![
            Fact::NonNull(ValueId(1)),
            Fact::StableBacking(ValueId(1)),
            Fact::OwnDataProperty(ValueId(1), super::PropertyKey::Static(2)),
            Fact::OwnDataProperty(ValueId(2), super::PropertyKey::Dynamic),
        ];
        let reads = vec![
            FootprintRegion::Lease(LeaseInterval { base: ValueId(1), start: 0, end: 64 }),
            FootprintRegion::Prop { base: ValueId(1), key: 2 },
            FootprintRegion::PropsAll { base: ValueId(2) },
            FootprintRegion::LeaseMeta { base: ValueId(1) },
        ];
        let writes = vec![FootprintRegion::Lease(LeaseInterval {
            base: ValueId(1),
            start: 8,
            end: 16,
        })];
        let fp = emit_declared_footprint(&reads, &writes, &facts, 11);
        assert!(!fp.is_unknown());
        assert_eq!(verify_summary_footprint(&fp, &facts, 11), Ok(()));
        // The same claim under a different epoch is stale, not wrong.
        assert_eq!(
            verify_summary_footprint(&fp, &facts, 12),
            Err(SummaryFootprintError::StaleEpoch { claimed: 11, expected: 12 })
        );
    }
}
