//! MemorySSA overlay over PC-SSA — BASELINE Phase 4.1 (`src/ir/pcssa/memory.rs`).
//!
//! A virtual memory-dependence graph layered on top of the PC-SSA value
//! graph. Every memory-touching op (`Load`/`Store`/`Alloc`/`AllocArray`/
//! `LoadElem`/`StoreElem`/`TypedArrayLoad`/`TypedArrayStore`/`GetProp`/
//! `SetProp`/`Call`/`Other`) gets a [`MemVersion`]; every read gets a
//! [`MemUseRec`] pointing at the version that reaches it; joins insert
//! EdgeId-keyed memory φ-nodes ([`MemPhiRec`]).
//!
//! # Fail-closed discipline (finding F3)
//!
//! The overlay never *invents* precision. A missing effect summary, an
//! unmodeled op, or an observable call is a `MemLoc::Top` clobber that kills
//! every tracked location. [`MemorySsaOverlay::alias_verdict`] answers
//! `MayAlias` unless the two locations are categorically disjoint **or** an
//! admitted [`Fact::NoAlias`] — one that passed its independent witness
//! checker — covers the two bases. Unknown is always may-alias.
//!
//! # Two independent derivations
//!
//! [`build_memory_ssa`] is the standard MemorySSA construction: a
//! reverse-post-order worklist fixpoint over the CFG, one reaching version
//! per location per block, EdgeId-keyed memory φs at joins.
//! [`verify_memory_ssa`] re-derives the reaching versions with a *different*
//! algorithm — a symbolic set-valued fixpoint over the CFG that shares no
//! code with the builder — and cross-checks every use, every φ operand
//! against the live predecessor edges, every def-use chain, and every fact
//! the overlay relied on. A tampered overlay is rejected, not trusted (A8.4).

use super::cfg::Cfg;
use super::effects::{EffectSummary, Location};
use super::ids::{BlockId, EdgeId, InstId, ValueId};
use super::ops::PcOp;
use super::verify_dominance::{compute_dominators, dominates};
use crate::ir::facts::grammar::Fact;
use crate::ir::facts::validity::DominatorTree;
use crate::ir::facts::witness::{check_fact, WitnessContext};
use crate::verify::PcssaFunction;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::Instant;

/// The `Global` slot meaning "every global / module-scope slot".
pub const GLOBAL_ALL: u32 = u32::MAX;

/// An abstract memory location the overlay tracks.
///
/// The categories are the ones BASELINE Phase 4.1 names — object field,
/// array element, typed-array buffer, global — plus the two coarse buckets
/// needed to stay sound (`ObjectAllFields` for a dynamic property key,
/// `Top` for an unknown effect).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemLoc {
    /// One object field: base object + byte offset.
    ObjectField { base: ValueId, offset: u32 },
    /// Every field of `base` (a dynamic property key: `GetProp`/`SetProp`).
    ObjectAllFields { base: ValueId },
    /// The element storage of a JS array (`LoadElem`/`StoreElem`).
    ArrayElements { base: ValueId },
    /// The length slot of a JS array.
    ArrayLength { base: ValueId },
    /// The backing buffer of a typed array (`TypedArrayLoad`/`TypedArrayStore`).
    TypedArrayBuffer { base: ValueId },
    /// A global / module-scope slot.
    Global { slot: u32 },
    /// The bump allocator's state word.
    BumpState,
    /// Unknown location — clobbers every tracked location.
    Top,
}

impl MemLoc {
    /// The base value this location is rooted at, if any.
    pub fn base(&self) -> Option<ValueId> {
        match self {
            MemLoc::ObjectField { base, .. }
            | MemLoc::ObjectAllFields { base }
            | MemLoc::ArrayElements { base }
            | MemLoc::ArrayLength { base }
            | MemLoc::TypedArrayBuffer { base } => Some(*base),
            MemLoc::Global { .. } | MemLoc::BumpState | MemLoc::Top => None,
        }
    }

    /// Does a write to `self` possibly affect a read of `other`?
    ///
    /// Deliberately coarse — this is the *categorical* relation, provable
    /// from the location shapes alone:
    ///
    /// * two different fixed offsets of the **same** base value are disjoint;
    /// * `BumpState` and distinct global slots are disjoint;
    /// * **everything else may alias**, because two *different* base values
    ///   may still denote the same heap object (`p = Load(x,0)` and
    ///   `q = Load(x,8)` can both be `o`).
    ///
    /// Sharpening beyond that requires an admitted [`Fact::NoAlias`] and goes
    /// through [`may_alias_with`], never through this function.
    pub fn may_alias(&self, other: &Self) -> bool {
        use MemLoc::*;
        match (self, other) {
            (Top, _) | (_, Top) => true,
            (BumpState, BumpState) => true,
            (BumpState, _) | (_, BumpState) => false,
            // Distinct global slots are disjoint; `GLOBAL_ALL` covers all.
            (Global { slot: a }, Global { slot: b }) => {
                *a == *b || *a == GLOBAL_ALL || *b == GLOBAL_ALL
            }
            // A global slot lives in the global object's storage, which is
            // reachable through an ordinary object value: stay conservative.
            (Global { .. }, _) | (_, Global { .. }) => true,
            // Fixed offsets into one base value: disjoint iff the offsets
            // differ. A differing *base* is not evidence of disjointness.
            (ObjectField { base: a, offset: oa }, ObjectField { base: b, offset: ob }) => {
                a != b || oa == ob
            }
            // Every remaining pair is rooted at a base value (or is `Top`,
            // handled above). A whole-object / whole-elements / length /
            // buffer write covers the corresponding read of that object, and
            // a differing base is not evidence of disjointness either.
            _ => true,
        }
    }

    /// `true` when the two locations are *provably* disjoint (no fact needed).
    pub fn is_disjoint(&self, other: &Self) -> bool {
        !self.may_alias(other)
    }
}

/// Does a def at `def_loc` reach a query for `query`?
///
/// `Top` is asymmetric: a query for `Top` only matches a `Top` def, while a
/// `Top` def matches every query.
pub fn loc_matches(def_loc: &MemLoc, query: &MemLoc) -> bool {
    if *query == MemLoc::Top {
        *def_loc == MemLoc::Top
    } else {
        def_loc.may_alias(query)
    }
}

/// The overlay's alias relation: [`MemLoc::may_alias`] sharpened by the
/// *admitted* facts in `facts`.
///
/// This is the single place the overlay is allowed to conclude "no alias"
/// from anything other than the location categories themselves, and it is
/// what the builder, [`MemorySsaOverlay::alias_verdict`] and the independent
/// verifier all call — so a fact that sharpens one of them sharpens all
/// three, and a forged fact that the witness checker refused can never
/// sharpen any of them (fail closed; BASELINE finding F3).
pub fn may_alias_with(facts: &FactSet, a: &MemLoc, b: &MemLoc) -> bool {
    a.may_alias(b) && !facts.no_alias_locs(a, b)
}

/// Does a def at `def_loc` affect a query for `query`?
///
/// This is [`loc_matches`] sharpened by the admitted facts, and it is the
/// single relation the builder's transfer function and the independent
/// verifier's re-derivation both use.
///
/// `MemLoc::Top` is the *unknown* chain, not a location an ordinary write
/// touches: a def enters it only when the def's own effect is unknown (which
/// the builder routes through [`MemEvent::top_clobber`] instead). Without this
/// guard every store would look like it clobbered the `Top` chain and every
/// join would grow a spurious φ.
pub fn def_affects(facts: &FactSet, def_loc: &MemLoc, query: &MemLoc) -> bool {
    loc_matches(def_loc, query) && !facts.no_alias_locs(def_loc, query)
}

/// Convert an effect-summary [`Location`] into overlay locations.
///
/// `Location::Elements` does not distinguish a JS array's element storage
/// from a typed array's buffer, so it maps to *both* (they may-alias on a
/// shared base anyway). `AnyElements`/`Top` widen to `MemLoc::Top`.
pub fn locs_from_location(l: &Location, out: &mut Vec<MemLoc>) {
    match l {
        Location::Scalar(_) => {} // a register value, not memory
        Location::Field(v, off) => out.push(MemLoc::ObjectField {
            base: *v,
            offset: *off,
        }),
        Location::AllFields(v) => out.push(MemLoc::ObjectAllFields { base: *v }),
        Location::Elements(v) => {
            out.push(MemLoc::ArrayElements { base: *v });
            out.push(MemLoc::TypedArrayBuffer { base: *v });
        }
        Location::AnyElements | Location::Top => out.push(MemLoc::Top),
        Location::Globals => out.push(MemLoc::Global { slot: GLOBAL_ALL }),
        Location::BumpState => out.push(MemLoc::BumpState),
    }
}

/// Stable ID of a memory version (a def). Never reused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MemVersionId(pub u32);

/// Stable ID of a memory use (a read).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MemSsaUseId(pub u32);

/// Stable ID of a memory φ-node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MemSsaPhiId(pub u32);

/// What produced a memory version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemVersionKind {
    /// Function entry (the ambient state every function starts from).
    Entry,
    /// A concrete defining instruction.
    Def(InstId),
    /// A join φ-node.
    Phi(MemSsaPhiId),
}

/// One memory version: the state of [`MemVersion::loc`] after
/// [`MemVersion::kind`] executed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemVersion {
    pub id: MemVersionId,
    pub kind: MemVersionKind,
    pub loc: MemLoc,
}

/// One memory use: instruction `inst` read `loc`, observing `version`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemUseRec {
    pub id: MemSsaUseId,
    pub inst: InstId,
    pub loc: MemLoc,
    pub version: MemVersionId,
}

/// A memory φ-node at `block` for `loc`, one operand per live predecessor
/// edge (EdgeId-keyed, the same discipline as PC-SSA value φ-nodes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemPhiRec {
    pub id: MemSsaPhiId,
    pub block: BlockId,
    pub loc: MemLoc,
    pub operands: BTreeMap<EdgeId, MemVersionId>,
}

/// The facts the overlay is allowed to consult.
///
/// A fact is admitted **only** after it passes its independent witness
/// checker ([`check_fact`]). Everything else is recorded in
/// [`FactSet::rejected`] and ignored, so a forged `NoAlias` can never
/// sharpen a query. The set is the single gate between producer claims and
/// the overlay's answers.
#[derive(Debug, Clone, Default)]
pub struct FactSet {
    no_alias: BTreeSet<(ValueId, ValueId)>,
    mem_dep_free: BTreeSet<InstId>,
    admitted: Vec<Fact>,
    rejected: Vec<(Fact, String)>,
}

impl FactSet {
    /// An empty set: every query fails closed to `MayAlias`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Admit exactly those `facts` the IR witnesses.
    pub fn admit_all(
        facts: &[Fact],
        func: &PcssaFunction,
        cfg: &Cfg,
        effects: &HashMap<InstId, EffectSummary>,
    ) -> Self {
        let doms = DominatorTree::from_cfg(cfg);
        let ctx = WitnessContext::new(func, effects, &doms);
        let mut set = Self::default();
        for f in facts {
            match check_fact(f, &ctx) {
                Ok(()) => set.admit(f),
                Err(e) => set.rejected.push((f.clone(), e.to_string())),
            }
        }
        set
    }

    /// Admit one already-checked fact (used by tests and by callers that ran
    /// their own checker).
    pub fn admit(&mut self, fact: &Fact) {
        match fact {
            Fact::NoAlias(a, b) => {
                let key = if a <= b { (*a, *b) } else { (*b, *a) };
                self.no_alias.insert(key);
            }
            Fact::MemoryDependenceFree(i) => {
                self.mem_dep_free.insert(*i);
            }
            _ => {}
        }
        self.admitted.push(fact.clone());
    }

    /// Is there an admitted `NoAlias` between `a` and `b`?
    pub fn no_alias(&self, a: ValueId, b: ValueId) -> bool {
        let key = if a <= b { (a, b) } else { (b, a) };
        self.no_alias.contains(&key)
    }

    /// Is there an admitted `NoAlias` between the bases of `x` and `y`?
    ///
    /// Only object-rooted locations have a base; a location without one
    /// (`Global`, `BumpState`, `Top`) can never be covered by a fact, so the
    /// categorical answer stands. This is the *only* way the overlay is
    /// allowed to sharpen [`MemLoc::may_alias`] — see [`may_alias_with`].
    pub fn no_alias_locs(&self, x: &MemLoc, y: &MemLoc) -> bool {
        match (x.base(), y.base()) {
            (Some(a), Some(b)) => self.no_alias(a, b),
            _ => false,
        }
    }

    /// Is there an admitted `MemoryDependenceFree` for `inst`?
    pub fn memory_dependence_free(&self, inst: InstId) -> bool {
        self.mem_dep_free.contains(&inst)
    }

    /// Every admitted fact, in admission order.
    pub fn admitted(&self) -> &[Fact] {
        &self.admitted
    }

    /// Every fact the witness checker refused, with the reason.
    pub fn rejected(&self) -> &[(Fact, String)] {
        &self.rejected
    }
}

/// The memory effect of one instruction, as the overlay models it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemEvent {
    /// The block the instruction lives in.
    pub block: BlockId,
    /// Locations read.
    pub reads: Vec<MemLoc>,
    /// Locations written.
    pub writes: Vec<MemLoc>,
    /// The write effect is unknown: a `Top` clobber (fail closed).
    pub top_clobber: bool,
    /// The read effect is unknown: a read of the `Top` chain (fail closed).
    pub top_read: bool,
}

impl Default for MemEvent {
    /// A pure event (no memory effect) in the entry block.
    fn default() -> Self {
        Self {
            block: BlockId(0),
            reads: Vec::new(),
            writes: Vec::new(),
            top_clobber: false,
            top_read: false,
        }
    }
}

impl MemEvent {
    fn is_empty(&self) -> bool {
        !self.top_clobber && !self.top_read && self.reads.is_empty() && self.writes.is_empty()
    }
}

/// Does `op` touch memory at all? (Mirrors the witness checker's
/// `is_memory_op` so the two agree on what "memory op" means.)
fn is_memory_op(op: &PcOp) -> bool {
    matches!(
        op,
        PcOp::Load { .. }
            | PcOp::Store { .. }
            | PcOp::Alloc { .. }
            | PcOp::AllocArray { .. }
            | PcOp::LoadElem { .. }
            | PcOp::StoreElem { .. }
            | PcOp::TypedArrayLoad { .. }
            | PcOp::TypedArrayStore { .. }
            | PcOp::GetProp { .. }
            | PcOp::SetProp { .. }
            | PcOp::Call { .. }
            | PcOp::Throw { .. }
    )
}

/// Derive the memory event of one instruction.
///
/// `result_of` maps an instruction to the value it defines (needed for
/// `Alloc`, whose def is the fresh object's own storage).
fn event_of(
    inst: InstId,
    block: BlockId,
    op: &PcOp,
    result_of: &HashMap<InstId, ValueId>,
    effects: &HashMap<InstId, EffectSummary>,
    facts: &FactSet,
) -> MemEvent {
    // Fact gate: an admitted `MemoryDependenceFree` proves the instruction
    // has no memory dependence, so it contributes no def and no use. This is
    // the only way a `PcOp::Other` (or a pure op with no effect summary)
    // escapes the fail-closed `Top` clobber.
    if facts.memory_dependence_free(inst) {
        return MemEvent::default();
    }
    let mut ev = MemEvent {
        block,
        ..MemEvent::default()
    };
    match op {
        PcOp::Load { addr, offset } => ev.reads.push(MemLoc::ObjectField {
            base: *addr,
            offset: *offset as u32,
        }),
        PcOp::Store { addr, offset, .. } => ev.writes.push(MemLoc::ObjectField {
            base: *addr,
            offset: *offset as u32,
        }),
        PcOp::Alloc { .. } => match result_of.get(&inst) {
            // A fresh allocation defines its own object's storage.
            Some(v) => ev.writes.push(MemLoc::ObjectAllFields { base: *v }),
            // No registered result: malformed, fail closed.
            None => ev.top_clobber = true,
        },
        PcOp::AllocArray { .. } => match result_of.get(&inst) {
            Some(v) => {
                ev.writes.push(MemLoc::ObjectAllFields { base: *v });
                ev.writes.push(MemLoc::ArrayElements { base: *v });
                ev.writes.push(MemLoc::ArrayLength { base: *v });
            }
            None => ev.top_clobber = true,
        },
        PcOp::ArrayLength { arr } => ev.reads.push(MemLoc::ArrayLength { base: *arr }),
        PcOp::LoadElem { arr, .. } => ev.reads.push(MemLoc::ArrayElements { base: *arr }),
        // An element store can change the length too.
        PcOp::StoreElem { arr, .. } => {
            ev.writes.push(MemLoc::ArrayElements { base: *arr });
            ev.writes.push(MemLoc::ArrayLength { base: *arr });
        }
        PcOp::TypedArrayLoad { arr, .. } => ev.reads.push(MemLoc::TypedArrayBuffer { base: *arr }),
        PcOp::TypedArrayStore { arr, .. } => {
            ev.writes.push(MemLoc::TypedArrayBuffer { base: *arr })
        }
        // A type assertion, not a memory access.
        PcOp::TypedArrayKind { .. } => {}
        PcOp::GetProp { obj, .. } => ev.reads.push(MemLoc::ObjectAllFields { base: *obj }),
        PcOp::SetProp { obj, .. } => ev.writes.push(MemLoc::ObjectAllFields { base: *obj }),
        PcOp::Call { .. } => match effects.get(&inst) {
            // No summary at all: fail closed in both directions.
            None => {
                ev.top_clobber = true;
                ev.top_read = true;
            }
            Some(e) => {
                if e.is_observable() || e.writes.is_top() {
                    ev.top_clobber = true;
                } else {
                    for l in e.writes.iter() {
                        locs_from_location(l, &mut ev.writes);
                    }
                    if ev.writes.iter().any(|l| *l == MemLoc::Top) {
                        ev.top_clobber = true;
                        ev.writes.clear();
                    }
                }
                if e.reads.is_top() {
                    ev.top_read = true;
                } else {
                    for l in e.reads.iter() {
                        locs_from_location(l, &mut ev.reads);
                    }
                    if ev.reads.iter().any(|l| *l == MemLoc::Top) {
                        ev.top_read = true;
                        ev.reads.clear();
                    }
                }
            }
        },
        // Unmodeled op: fail closed.
        PcOp::Other => {
            ev.top_clobber = true;
            ev.top_read = true;
        }
        _ => {}
    }
    ev
}

/// Derive every memory event of `func`, keyed by instruction.
pub fn derive_memory_events(
    func: &PcssaFunction,
    effects: &HashMap<InstId, EffectSummary>,
    facts: &FactSet,
) -> BTreeMap<InstId, MemEvent> {
    // Invert the CORRECTION-C registry once (PcssaFunction::inst_result is a
    // linear scan).
    let mut result_of: HashMap<InstId, ValueId> = HashMap::new();
    for (&v, d) in &func.value_defs {
        if let Some(i) = d.as_instruction() {
            result_of.insert(i, v);
        }
    }
    let mut out = BTreeMap::new();
    for (&b, insts) in &func.blocks {
        for &inst in insts {
            let Some(op) = func.op(inst) else { continue };
            if !is_memory_op(op) && !matches!(op, PcOp::Other) {
                continue;
            }
            let ev = event_of(inst, b, op, &result_of, effects, facts);
            if !ev.is_empty() {
                out.insert(inst, ev);
            }
        }
    }
    out
}

/// Every location the events mention, plus `Top`, sorted and deduplicated.
pub fn enumerate_locations(events: &BTreeMap<InstId, MemEvent>) -> Vec<MemLoc> {
    let mut set: BTreeSet<MemLoc> = BTreeSet::new();
    set.insert(MemLoc::Top);
    for ev in events.values() {
        for l in ev.reads.iter().chain(ev.writes.iter()) {
            set.insert(*l);
        }
    }
    set.into_iter().collect()
}

/// Construction statistics (also the timing evidence for the query-cost
/// measurement).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemorySsaStats {
    pub blocks: usize,
    pub locations: usize,
    pub versions: usize,
    pub uses: usize,
    pub phis: usize,
    pub defs: usize,
    pub top_clobbers: usize,
    /// RPO fixpoint passes the builder needed.
    pub passes: u32,
    /// `false` when the pass cap was hit without the exit maps stabilising
    /// (a pathological CFG). The overlay is then untrustworthy and the
    /// independent verifier is expected to reject it.
    pub converged: bool,
    /// Wall-clock nanoseconds spent building the overlay.
    pub build_ns: u64,
}

/// The MemorySSA overlay of one PC-SSA function.
#[derive(Debug, Clone)]
pub struct MemorySsaOverlay {
    entry: BlockId,
    /// Every tracked location, sorted (includes `Top`).
    locations: Vec<MemLoc>,
    versions: Vec<MemVersion>,
    uses: Vec<MemUseRec>,
    phis: BTreeMap<MemSsaPhiId, MemPhiRec>,
    /// block → location → version visible at block entry.
    entry_versions: BTreeMap<BlockId, BTreeMap<MemLoc, MemVersionId>>,
    /// block → location → version visible at block exit.
    exit_versions: BTreeMap<BlockId, BTreeMap<MemLoc, MemVersionId>>,
    /// block → defs in program order.
    block_defs: BTreeMap<BlockId, Vec<(InstId, MemVersionId)>>,
    /// version → the uses that read it (def-use chain).
    use_chains: BTreeMap<MemVersionId, Vec<MemSsaUseId>>,
    /// instruction → its block.
    inst_blocks: HashMap<InstId, BlockId>,
    idom: HashMap<BlockId, BlockId>,
    facts: FactSet,
    events: BTreeMap<InstId, MemEvent>,
    stats: MemorySsaStats,
    next_version: u32,
    next_use: u32,
    next_phi: u32,
}

impl MemorySsaOverlay {
    /// An empty overlay (no instructions).
    pub fn new(entry: BlockId) -> Self {
        Self {
            entry,
            locations: Vec::new(),
            versions: Vec::new(),
            uses: Vec::new(),
            phis: BTreeMap::new(),
            entry_versions: BTreeMap::new(),
            exit_versions: BTreeMap::new(),
            block_defs: BTreeMap::new(),
            use_chains: BTreeMap::new(),
            inst_blocks: HashMap::new(),
            idom: HashMap::new(),
            facts: FactSet::new(),
            events: BTreeMap::new(),
            stats: MemorySsaStats::default(),
            next_version: 0,
            next_use: 0,
            next_phi: 0,
        }
    }

    fn alloc_version(&mut self, kind: MemVersionKind, loc: MemLoc) -> MemVersionId {
        let id = MemVersionId(self.next_version);
        self.next_version += 1;
        self.versions.push(MemVersion { id, kind, loc });
        id
    }

    fn alloc_use(&mut self, inst: InstId, loc: MemLoc, version: MemVersionId) -> MemSsaUseId {
        let id = MemSsaUseId(self.next_use);
        self.next_use += 1;
        self.uses.push(MemUseRec {
            id,
            inst,
            loc,
            version,
        });
        id
    }

    // ---------------------------------------------------------------
    // Accessors
    // ---------------------------------------------------------------

    /// The function's entry block.
    pub fn entry(&self) -> BlockId {
        self.entry
    }

    /// Every tracked location (sorted, includes `Top`).
    pub fn locations(&self) -> &[MemLoc] {
        &self.locations
    }

    /// Every memory version, in allocation order.
    pub fn versions(&self) -> &[MemVersion] {
        &self.versions
    }

    /// Every memory use, in allocation order.
    pub fn uses(&self) -> &[MemUseRec] {
        &self.uses
    }

    /// Every memory φ-node.
    pub fn phis(&self) -> &BTreeMap<MemSsaPhiId, MemPhiRec> {
        &self.phis
    }

    /// The version record.
    pub fn version(&self, id: MemVersionId) -> Option<&MemVersion> {
        self.versions.get(id.0 as usize)
    }

    /// The use record.
    pub fn use_record(&self, id: MemSsaUseId) -> Option<&MemUseRec> {
        self.uses.get(id.0 as usize)
    }

    /// The φ record.
    pub fn phi(&self, id: MemSsaPhiId) -> Option<&MemPhiRec> {
        self.phis.get(&id)
    }

    /// The block an instruction lives in.
    pub fn inst_block(&self, inst: InstId) -> Option<BlockId> {
        self.inst_blocks.get(&inst).copied()
    }

    /// The memory events the overlay was built from.
    pub fn events(&self) -> &BTreeMap<InstId, MemEvent> {
        &self.events
    }

    /// The admitted facts the overlay consulted.
    pub fn facts(&self) -> &FactSet {
        &self.facts
    }

    /// Construction statistics.
    pub fn stats(&self) -> &MemorySsaStats {
        &self.stats
    }

    /// The defs of `block`, in program order.
    pub fn block_defs(&self, block: BlockId) -> &[(InstId, MemVersionId)] {
        self.block_defs.get(&block).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// The version of `loc` visible at `block`'s entry.
    pub fn entry_version(&self, block: BlockId, loc: &MemLoc) -> Option<MemVersionId> {
        self.entry_versions.get(&block).and_then(|m| m.get(loc)).copied()
    }

    /// The version of `loc` visible at `block`'s exit.
    pub fn exit_version(&self, block: BlockId, loc: &MemLoc) -> Option<MemVersionId> {
        self.exit_versions.get(&block).and_then(|m| m.get(loc)).copied()
    }

    /// The uses that read `version` (its def-use chain).
    pub fn def_use_chain(&self, version: MemVersionId) -> &[MemSsaUseId] {
        self.use_chains.get(&version).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// The uses recorded at `inst`.
    pub fn uses_at(&self, inst: InstId) -> impl Iterator<Item = &MemUseRec> {
        self.uses.iter().filter(move |u| u.inst == inst)
    }

    /// The version of `loc` visible immediately *before* `inst` executes.
    pub fn version_at(&self, inst: InstId, loc: &MemLoc) -> Option<MemVersionId> {
        let b = self.inst_block(inst)?;
        if let Some(defs) = self.block_defs.get(&b) {
            for (i, v) in defs.iter().rev() {
                if *i >= inst {
                    continue;
                }
                if loc_matches(&self.versions[v.0 as usize].loc, loc) {
                    return Some(*v);
                }
            }
        }
        self.entry_version(b, loc)
    }

    /// Does the memory read at `use_inst` (transitively, through φ-nodes)
    /// observe the version defined by `def_inst`?
    pub fn depends_on(&self, use_inst: InstId, def_inst: InstId) -> bool {
        let mut seen = BTreeSet::new();
        self.uses_at(use_inst).any(|u| self.version_reaches(u.version, def_inst, &mut seen))
    }

    fn version_reaches(
        &self,
        v: MemVersionId,
        def_inst: InstId,
        seen: &mut BTreeSet<MemVersionId>,
    ) -> bool {
        if !seen.insert(v) {
            return false;
        }
        match self.versions[v.0 as usize].kind {
            MemVersionKind::Def(i) => i == def_inst,
            MemVersionKind::Phi(id) => self
                .phis
                .get(&id)
                .map_or(false, |p| {
                    p.operands.values().any(|&o| self.version_reaches(o, def_inst, seen))
                }),
            MemVersionKind::Entry => false,
        }
    }

    /// Does `inst` write a location that may affect a read of `loc`?
    pub fn clobbers(&self, inst: InstId, loc: &MemLoc) -> bool {
        let Some(b) = self.inst_block(inst) else { return false };
        self.block_defs(b).iter().any(|(i, v)| {
            *i == inst && loc_matches(&self.versions[v.0 as usize].loc, loc)
        })
    }

    /// Is `inst` a `Top` clobber (unknown write effect)?
    pub fn is_top_clobber(&self, inst: InstId) -> bool {
        let Some(b) = self.inst_block(inst) else { return false };
        self.block_defs(b)
            .iter()
            .any(|(i, v)| *i == inst && self.versions[v.0 as usize].loc == MemLoc::Top)
    }
}

/// Why two locations are provably disjoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoAliasBasis {
    /// The locations are categorically disjoint (different universes,
    /// different global slots, different field offsets).
    DistinctLocations,
    /// An admitted `Fact::NoAlias` covers the two base values.
    WitnessedFact { a: ValueId, b: ValueId },
}

/// Why the overlay refuses to claim disjointness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MayAliasReason {
    /// The two locations are the same (or overlapping) abstract location.
    SameLocation,
    /// The bases differ but nothing proves they are distinct objects.
    UnknownBase,
    /// One side has no base value to reason about.
    OpaqueLocation,
}

/// The answer to a may-alias query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AliasVerdict {
    /// Provably disjoint.
    NoAlias(NoAliasBasis),
    /// Fail-closed: assume they may alias.
    MayAlias(MayAliasReason),
}

impl AliasVerdict {
    /// `true` only for a proven-disjoint answer.
    pub fn is_no_alias(&self) -> bool {
        matches!(self, AliasVerdict::NoAlias(_))
    }
}

impl MemorySsaOverlay {
    /// Answer a may-alias query between two abstract locations.
    ///
    /// **Fail closed.** `MayAlias` unless the locations are categorically
    /// disjoint, or an *admitted* `Fact::NoAlias` (one that passed its
    /// independent witness checker) covers the two bases. A forged or
    /// unwitnessed fact is never in [`FactSet`], so it cannot reach here.
    pub fn alias_verdict(&self, a: &MemLoc, b: &MemLoc) -> AliasVerdict {
        if a.is_disjoint(b) {
            return AliasVerdict::NoAlias(NoAliasBasis::DistinctLocations);
        }
        match (a.base(), b.base()) {
            (Some(x), Some(y)) if x == y => AliasVerdict::MayAlias(MayAliasReason::SameLocation),
            (Some(x), Some(y)) => {
                if self.facts.no_alias(x, y) {
                    AliasVerdict::NoAlias(NoAliasBasis::WitnessedFact { a: x, b: y })
                } else {
                    AliasVerdict::MayAlias(MayAliasReason::UnknownBase)
                }
            }
            _ => AliasVerdict::MayAlias(MayAliasReason::OpaqueLocation),
        }
    }

    /// The relation the overlay itself was built with: [`MemLoc::may_alias`]
    /// sharpened by this overlay's admitted facts. A def at `def_loc` affects
    /// a query for `query` exactly when this returns `true`.
    pub fn clobbers_with_facts(&self, def_loc: &MemLoc, query: &MemLoc) -> bool {
        may_alias_with(&self.facts, def_loc, query)
    }

    /// Structural may-alias only (no facts). Always the conservative answer.
    pub fn may_alias(&self, a: &MemLoc, b: &MemLoc) -> bool {
        a.may_alias(b)
    }

    /// Cost of answering alias queries, measured over every ordered pair of
    /// tracked locations, `iterations` times.
    pub fn measure_query_cost(&self, iterations: u32) -> QueryCost {
        let pairs: Vec<(&MemLoc, &MemLoc)> = self
            .locations
            .iter()
            .flat_map(|a| self.locations.iter().map(move |b| (a, b)))
            .collect();
        let queries = (pairs.len() as u64) * (iterations as u64);
        let started = Instant::now();
        let mut no_alias = 0u64;
        for _ in 0..iterations {
            for (a, b) in &pairs {
                if self.alias_verdict(a, b).is_no_alias() {
                    no_alias += 1;
                }
            }
        }
        let elapsed = started.elapsed().as_nanos() as u64;
        QueryCost {
            queries,
            no_alias,
            total_ns: elapsed,
            ns_per_query: if queries == 0 { 0 } else { elapsed / queries },
        }
    }
}

/// Result of [`MemorySsaOverlay::measure_query_cost`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QueryCost {
    pub queries: u64,
    pub no_alias: u64,
    pub total_ns: u64,
    pub ns_per_query: u64,
}

/// Reverse post-order of the blocks reachable from `entry` (deterministic:
/// successors are visited in ascending EdgeId order).
///
/// RPO is the only order in which a block's join can be computed in one
/// pass: every predecessor of a reachable block is reachable and appears
/// earlier, so all predecessor exit versions are final when the join runs.
pub fn reverse_post_order(cfg: &Cfg, entry: BlockId) -> Vec<BlockId> {
    let mut post: Vec<BlockId> = Vec::new();
    let mut visited: BTreeSet<BlockId> = BTreeSet::new();
    // Iterative DFS with an explicit "enter/exit" marker so that the
    // post-order is produced without recursion (deep CFGs must not blow the
    // stack).
    let mut work: Vec<(BlockId, bool)> = vec![(entry, false)];
    while let Some((b, expanded)) = work.pop() {
        if expanded {
            post.push(b);
            continue;
        }
        if !visited.insert(b) {
            continue;
        }
        work.push((b, true));
        // Push successors in reverse so the lowest EdgeId is popped first.
        let succs: Vec<BlockId> = cfg
            .successors(b)
            .filter_map(|e| cfg.edge(e).map(|ed| ed.target))
            .collect();
        for t in succs.into_iter().rev() {
            if !visited.contains(&t) {
                work.push((t, false));
            }
        }
    }
    post.reverse();
    post
}

/// Identity of a memory version, independent of allocation order.
///
/// Keying versions by identity (rather than by allocation sequence) is what
/// makes the builder's fixpoint idempotent: re-running a pass reuses the
/// same [`MemVersionId`] for the same def, so "the exit map stopped
/// changing" is a well-defined convergence test.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum VersionKey {
    /// The ambient entry state of one location.
    Entry,
    /// A concrete def of `loc` by `inst` (`Top` for a clobber).
    Def(InstId, MemLoc),
    /// The join φ of `loc` at `block`.
    Phi(BlockId, MemLoc),
}

/// A deliberate defect injected into an overlay by the adversarial tests —
/// the same discipline as [`crate::ir::pcssa::verify_structural::apply_fault`].
///
/// Production code never calls this. It exists so the independent verifier
/// can be shown to *reject* a tampered overlay rather than merely to accept a
/// well-formed one (BASELINE finding F3: a valid fact is not a valid rewrite).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemorySsaFault {
    /// Point a use at the entry version of its location — a stale read that
    /// ignores an intervening def.
    StaleUse(MemSsaUseId),
    /// Drop a use from its version's def-use chain.
    DropUseFromChain(MemSsaUseId),
    /// Drop an instruction's memory event (a store that vanished from the
    /// model).
    DropEvent(InstId),
    /// Point a φ operand at the entry version of the φ's location.
    StalePhiOperand { phi: MemSsaPhiId, edge: EdgeId },
    /// Remove a φ operand for a live predecessor edge.
    DropPhiOperand { phi: MemSsaPhiId, edge: EdgeId },
    /// Remove a φ-node entirely (its version degrades to the entry state).
    DropPhi(MemSsaPhiId),
    /// Clear the builder's convergence witness. The verifier refuses to
    /// reason about an overlay whose fixpoint never stabilised.
    MarkUnconverged,
    /// Record a use of `loc` at `inst` that the instruction's op cannot
    /// produce — a dependence the overlay claims but cannot justify.
    InventUse { inst: InstId, loc: MemLoc },
}

/// Inject `fault` into `ov`. Never panics; a fault whose target does not
/// exist is a no-op (the caller picks IDs that exist).
pub fn apply_memory_fault(ov: &mut MemorySsaOverlay, fault: MemorySsaFault) {
    match fault {
        MemorySsaFault::StaleUse(u) => {
            let Some(rec) = ov.uses.get(u.0 as usize).cloned() else { return };
            let Some(entry) = ov
                .versions
                .iter()
                .find(|v| v.kind == MemVersionKind::Entry && v.loc == rec.loc)
                .map(|v| v.id)
            else {
                return;
            };
            if let Some(r) = ov.uses.get_mut(u.0 as usize) {
                r.version = entry;
            }
            // Keep the def-use chains consistent so the *stale-version* check
            // is what fires, not the chain check.
            if let Some(chain) = ov.use_chains.get_mut(&rec.version) {
                chain.retain(|c| *c != u);
            }
            ov.use_chains.entry(entry).or_default().push(u);
        }
        MemorySsaFault::DropUseFromChain(u) => {
            let Some(rec) = ov.uses.get(u.0 as usize).cloned() else { return };
            if let Some(chain) = ov.use_chains.get_mut(&rec.version) {
                chain.retain(|c| *c != u);
            }
        }
        MemorySsaFault::DropEvent(inst) => {
            ov.events.remove(&inst);
        }
        MemorySsaFault::StalePhiOperand { phi, edge } => {
            let Some(p) = ov.phis.get(&phi).cloned() else { return };
            let Some(entry) = ov
                .versions
                .iter()
                .find(|v| v.kind == MemVersionKind::Entry && v.loc == p.loc)
                .map(|v| v.id)
            else {
                return;
            };
            if let Some(pm) = ov.phis.get_mut(&phi) {
                pm.operands.insert(edge, entry);
            }
        }
        MemorySsaFault::DropPhiOperand { phi, edge } => {
            if let Some(pm) = ov.phis.get_mut(&phi) {
                pm.operands.remove(&edge);
            }
        }
        MemorySsaFault::DropPhi(phi) => {
            let Some(p) = ov.phis.get(&phi).cloned() else { return };
            let vid = ov
                .versions
                .iter()
                .find(|v| v.kind == MemVersionKind::Phi(phi) && v.loc == p.loc)
                .map(|v| v.id);
            if let Some(vid) = vid {
                if let Some(v) = ov.versions.get_mut(vid.0 as usize) {
                    v.kind = MemVersionKind::Entry;
                }
            }
            ov.phis.remove(&phi);
        }
        MemorySsaFault::MarkUnconverged => {
            ov.stats.converged = false;
        }
        MemorySsaFault::InventUse { inst, loc } => {
            // The entry version of `loc`: the most innocent-looking version
            // there is, which is exactly why an invented use must still be
            // caught — the op does not read that location at all.
            let Some(entry) = ov
                .versions
                .iter()
                .find(|v| v.kind == MemVersionKind::Entry && v.loc == loc)
                .map(|v| v.id)
            else {
                return;
            };
            let id = MemSsaUseId(ov.uses.len() as u32);
            ov.uses.push(MemUseRec {
                id,
                inst,
                loc,
                version: entry,
            });
            ov.use_chains.entry(entry).or_default().push(id);
        }
    }
}

/// Build the MemorySSA overlay of `func`.
///
/// The construction is the standard MemorySSA one: a reverse-post-order
/// worklist fixpoint over the CFG, one reaching version per location per
/// block, and EdgeId-keyed memory φ-nodes at joins. Every op whose effect is
/// unknown is a `Top` clobber that kills every tracked location.
///
/// A single RPO pass is *not* enough: in a loop the latch is visited after
/// the header, so the header's join would see the pre-loop state and no
/// loop-carried memory φ would appear. The pass is therefore repeated until
/// the exit maps stop changing (versions are keyed by identity, so the test
/// is exact). Reducible CFGs converge in `loop-nesting-depth + 1` passes;
/// the cap is `blocks + 4` and non-convergence is recorded in
/// [`MemorySsaStats::converged`] — the independent verifier is the gate that
/// rejects a non-converged (i.e. untrustworthy) overlay.
pub fn build_memory_ssa(
    func: &PcssaFunction,
    cfg: &Cfg,
    effects: &HashMap<InstId, EffectSummary>,
    facts: &FactSet,
) -> MemorySsaOverlay {
    let started = Instant::now();
    let events = derive_memory_events(func, effects, facts);
    let locations = enumerate_locations(&events);
    let idom = compute_dominators(cfg);

    let mut ov = MemorySsaOverlay::new(func.entry);
    ov.locations = locations.clone();
    ov.idom = idom.clone();
    ov.events = events.clone();
    ov.facts = facts.clone();

    // Instruction → block.
    for (&b, insts) in &func.blocks {
        for &inst in insts {
            ov.inst_blocks.insert(inst, b);
        }
    }

    // One entry version per tracked location.
    let mut entry_ver: BTreeMap<MemLoc, MemVersionId> = BTreeMap::new();
    for l in &locations {
        let id = ov.alloc_version(MemVersionKind::Entry, *l);
        entry_ver.insert(*l, id);
    }

    // Reverse post-order from the entry block, then any unreachable block.
    // Unreachable blocks are analysed last; nothing reachable reads them (an
    // edge into a reachable block makes its source reachable), so their
    // conservative joins cannot affect a reachable use.
    let mut order = reverse_post_order(cfg, func.entry);
    let reachable: BTreeSet<BlockId> = order.iter().copied().collect();
    let n = cfg.block_count();
    for i in 0..n {
        let b = BlockId(i);
        if !reachable.contains(&b) {
            order.push(b);
        }
    }

    // Predecessor edges of every block, in ascending EdgeId order (stable).
    let preds_of: BTreeMap<BlockId, Vec<(EdgeId, BlockId)>> = order
        .iter()
        .map(|&b| {
            let ps: Vec<(EdgeId, BlockId)> = cfg
                .predecessors(b)
                .filter_map(|e| cfg.edge(e).map(|ed| (e, ed.source)))
                .collect();
            (b, ps)
        })
        .collect();

    let mut keys: BTreeMap<VersionKey, MemVersionId> = BTreeMap::new();
    let mut phi_keys: BTreeMap<(BlockId, MemLoc), MemSsaPhiId> = BTreeMap::new();
    let max_passes = (order.len() as u32) + 4;
    let mut passes = 0u32;
    let mut converged = false;

    while passes < max_passes {
        passes += 1;
        let before = ov.exit_versions.clone();
        // Uses are rebuilt every pass (a back edge can change what a use
        // reads), so their IDs restart from zero each time.
        ov.uses.clear();
        ov.use_chains.clear();
        ov.next_use = 0;
        ov.block_defs.clear();

        for &b in &order {
            let insts = func.block_insts(b);
            let preds = preds_of.get(&b).map(|v| v.as_slice()).unwrap_or(&[]);
            // --- entry versions: join over the live predecessor edges ---
            let mut cur: BTreeMap<MemLoc, MemVersionId> = if b == func.entry || preds.is_empty() {
                entry_ver.clone()
            } else {
                let mut joined = BTreeMap::new();
                for l in &locations {
                    let incoming: Vec<MemVersionId> = preds
                        .iter()
                        .map(|(_, src)| {
                            ov.exit_versions
                                .get(src)
                                .and_then(|m| m.get(l))
                                .copied()
                                .unwrap_or(entry_ver[l])
                        })
                        .collect();
                    let first = incoming[0];
                    if incoming.iter().all(|v| *v == first) {
                        joined.insert(*l, first);
                    } else {
                        // Predecessors disagree: a memory φ-node for `l`.
                        let pid = *phi_keys.entry((b, *l)).or_insert_with(|| {
                            let pid = MemSsaPhiId(ov.next_phi);
                            ov.next_phi += 1;
                            pid
                        });
                        let vid = *keys
                            .entry(VersionKey::Phi(b, *l))
                            .or_insert_with(|| ov.alloc_version(MemVersionKind::Phi(pid), *l));
                        let operands: BTreeMap<EdgeId, MemVersionId> = preds
                            .iter()
                            .zip(incoming.iter())
                            .map(|((e, _), v)| (*e, *v))
                            .collect();
                        ov.phis.insert(
                            pid,
                            MemPhiRec {
                                id: pid,
                                block: b,
                                loc: *l,
                                operands,
                            },
                        );
                        joined.insert(*l, vid);
                    }
                }
                joined
            };

            ov.entry_versions.insert(b, cur.clone());

            // --- walk the block's instructions ---
            let mut defs_here: Vec<(InstId, MemVersionId)> = Vec::new();
            for &inst in insts {
                let Some(ev) = events.get(&inst) else { continue };
                for l in &ev.reads {
                    let v = cur.get(l).copied().unwrap_or(entry_ver[l]);
                    let id = ov.alloc_use(inst, *l, v);
                    ov.use_chains.entry(v).or_default().push(id);
                }
                if ev.top_clobber {
                    // A `Top` def kills every tracked location.
                    let v = *keys
                        .entry(VersionKey::Def(inst, MemLoc::Top))
                        .or_insert_with(|| ov.alloc_version(MemVersionKind::Def(inst), MemLoc::Top));
                    for l in &locations {
                        cur.insert(*l, v);
                    }
                    defs_here.push((inst, v));
                } else {
                    for l in &ev.writes {
                        let v = *keys
                            .entry(VersionKey::Def(inst, *l))
                            .or_insert_with(|| ov.alloc_version(MemVersionKind::Def(inst), *l));
                        // A def updates every location it may alias, so a
                        // dynamic-key store (`ObjectAllFields`) is visible to
                        // a later fixed-offset load of the same base. The
                        // relation is the fact-gated one: an admitted
                        // `NoAlias` between the bases removes the edge.
                        for q in &locations {
                            if def_affects(facts, l, q) {
                                cur.insert(*q, v);
                            }
                        }
                        defs_here.push((inst, v));
                    }
                }
            }
            ov.exit_versions.insert(b, cur);
            ov.block_defs.insert(b, defs_here);
        }

        if ov.exit_versions == before {
            converged = true;
            break;
        }
    }

    // A `Top` clobber is an *instruction* whose write effect is unknown; the
    // `Top` entry version is the ambient state, not a clobber.
    let top_clobbers = ov
        .versions
        .iter()
        .filter(|v| matches!(v.kind, MemVersionKind::Def(_)) && v.loc == MemLoc::Top)
        .count();
    let defs = ov
        .versions
        .iter()
        .filter(|v| matches!(v.kind, MemVersionKind::Def(_)))
        .count();
    ov.stats = MemorySsaStats {
        blocks: order.len(),
        locations: locations.len(),
        versions: ov.versions.len(),
        uses: ov.uses.len(),
        phis: ov.phis.len(),
        defs,
        top_clobbers,
        passes,
        converged,
        build_ns: started.elapsed().as_nanos() as u64,
    };
    ov
}

// =====================================================================
// Independent verifier
// =====================================================================

/// A defining site in the verifier's own derivation — deliberately *not* a
/// [`MemVersionId`], so a tampered overlay cannot make itself look right by
/// renumbering versions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum DefSite {
    /// The ambient entry state.
    Entry,
    /// A concrete defining instruction.
    Inst(InstId),
}

/// Why an overlay was rejected. Every variant names the exact artefact that
/// failed, so a producer can be pointed at the defect instead of guessing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemorySsaError {
    /// The builder's fixpoint never stabilised — the overlay is untrusted.
    NotConverged { passes: u32 },
    /// A memory op has no event (its effect was dropped from the model).
    MissingEvent { inst: InstId },
    /// An event names a location the overlay does not track.
    UntrackedLocation { inst: InstId, loc: MemLoc },
    /// A use reads a version that does not exist.
    UnknownVersion { use_id: MemSsaUseId, version: MemVersionId },
    /// A use's version does not match the independently derived reaching set.
    StaleVersion {
        use_id: MemSsaUseId,
        inst: InstId,
        loc: MemLoc,
        expected: BTreeSet<DefSite>,
        found: BTreeSet<DefSite>,
    },
    /// A use's version is not defined by anything that dominates the use.
    VersionNotDominating {
        use_id: MemSsaUseId,
        inst: InstId,
        def: InstId,
    },
    /// A use reads a φ that does not dominate the use's block.
    PhiNotDominating {
        use_id: MemSsaUseId,
        inst: InstId,
        phi_block: BlockId,
    },
    /// A φ operand names a version that does not exist.
    UnknownPhiOperand {
        phi: MemSsaPhiId,
        edge: EdgeId,
        version: MemVersionId,
    },
    /// A φ is missing an operand for a live predecessor edge.
    PhiMissingOperand { phi: MemSsaPhiId, edge: EdgeId },
    /// A φ has an operand for an edge that is not a live predecessor.
    PhiExtraOperand { phi: MemSsaPhiId, edge: EdgeId },
    /// A φ operand does not match the predecessor's independently derived
    /// exit set.
    PhiOperandMismatch {
        phi: MemSsaPhiId,
        edge: EdgeId,
        expected: BTreeSet<DefSite>,
        found: BTreeSet<DefSite>,
    },
    /// A φ is required at a join but absent.
    MissingPhi { block: BlockId, loc: MemLoc },
    /// A φ exists where the predecessors agree (spurious).
    SpuriousPhi { block: BlockId, loc: MemLoc },
    /// A def-use chain does not list exactly the uses that read the version.
    DefUseChainMismatch {
        version: MemVersionId,
        missing: Vec<MemSsaUseId>,
        extra: Vec<MemSsaUseId>,
    },
    /// A use is recorded for an instruction that does not read that location.
    UseNotReadByInst { use_id: MemSsaUseId, inst: InstId, loc: MemLoc },
    /// A fact the overlay relied on does not survive its witness checker.
    FactNotAdmitted { fact: Fact, reason: String },
    /// The overlay's admitted-fact set is not the caller's.
    FactSetMismatch { overlay: usize, caller: usize },
    /// An alias query answered `NoAlias` without categorical disjointness or
    /// an admitted fact (finding F3: a valid fact is not a valid rewrite).
    UnbackedNoAlias { a: MemLoc, b: MemLoc },
}

impl std::fmt::Display for MemorySsaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MemorySsaError::NotConverged { passes } => {
                write!(f, "memory-SSA fixpoint did not converge in {passes} passes")
            }
            MemorySsaError::MissingEvent { inst } => {
                write!(f, "InstId({}) is a memory op with no memory event", inst.0)
            }
            MemorySsaError::UntrackedLocation { inst, loc } => write!(
                f,
                "InstId({}) touches {loc:?}, which the overlay does not track",
                inst.0
            ),
            MemorySsaError::UnknownVersion { use_id, version } => write!(
                f,
                "use #{} reads non-existent memory version #{}",
                use_id.0, version.0
            ),
            MemorySsaError::StaleVersion {
                inst,
                loc,
                use_id,
                ..
            } => write!(
                f,
                "use #{} at InstId({}) reads a stale version for {loc:?}",
                use_id.0, inst.0
            ),
            MemorySsaError::VersionNotDominating { inst, def, use_id } => write!(
                f,
                "use #{} at InstId({}) reads a version defined by InstId({}), which does not dominate it",
                use_id.0, inst.0, def.0
            ),
            MemorySsaError::PhiNotDominating {
                use_id,
                inst,
                phi_block,
            } => write!(
                f,
                "use #{} at InstId({}) reads a memory φ at BlockId({}), which does not dominate it",
                use_id.0, inst.0, phi_block.0
            ),
            MemorySsaError::UnknownPhiOperand { phi, edge, version } => write!(
                f,
                "φ #{} operand for edge #{} names non-existent version #{}",
                phi.0, edge.0, version.0
            ),
            MemorySsaError::PhiMissingOperand { phi, edge } => {
                write!(f, "φ #{} has no operand for live edge #{}", phi.0, edge.0)
            }
            MemorySsaError::PhiExtraOperand { phi, edge } => write!(
                f,
                "φ #{} has an operand for edge #{}, which is not a live predecessor",
                phi.0, edge.0
            ),
            MemorySsaError::PhiOperandMismatch { phi, edge, .. } => write!(
                f,
                "φ #{} operand for edge #{} does not match the predecessor's exit state",
                phi.0, edge.0
            ),
            MemorySsaError::MissingPhi { block, loc } => {
                write!(f, "join at BlockId({}) needs a memory φ for {loc:?}", block.0)
            }
            MemorySsaError::SpuriousPhi { block, loc } => {
                write!(f, "a memory φ at BlockId({}) for {loc:?} exists where all predecessors agree", block.0)
            }
            MemorySsaError::DefUseChainMismatch { version, .. } => write!(
                f,
                "def-use chain of memory version #{} does not match its uses",
                version.0
            ),
            MemorySsaError::UseNotReadByInst { use_id, inst, loc } => write!(
                f,
                "use #{} records InstId({}) reading {loc:?}, which it does not read",
                use_id.0, inst.0
            ),
            MemorySsaError::FactNotAdmitted { fact, reason } => {
                write!(f, "fact {fact:?} is not admissible: {reason}")
            }
            MemorySsaError::FactSetMismatch { overlay, caller } => write!(
                f,
                "overlay admitted {overlay} facts but the caller admitted {caller}"
            ),
            MemorySsaError::UnbackedNoAlias { .. } => {
                write!(f, "alias query answered NoAlias with no proof behind it")
            }
        }
    }
}

impl std::error::Error for MemorySsaError {}

/// Access category of one op — the verifier's *independent* formulation of
/// the event model (category table, not the builder's push-based match).
#[derive(Debug, Clone, PartialEq, Eq)]
enum Class {
    FieldRead(ValueId, u32),
    FieldWrite(ValueId, u32),
    DynRead(ValueId),
    DynWrite(ValueId),
    ElemRead(ValueId),
    ElemWrite(ValueId),
    LenRead(ValueId),
    BufRead(ValueId),
    BufWrite(ValueId),
    FreshObject(ValueId),
    FreshArray(ValueId),
    CallRead,
    CallWrite,
    Unknown,
}

fn class_of(op: &PcOp, result_of: &HashMap<InstId, ValueId>, inst: InstId) -> Class {
    match op {
        PcOp::Load { addr, offset } => Class::FieldRead(*addr, *offset as u32),
        PcOp::Store { addr, offset, .. } => Class::FieldWrite(*addr, *offset as u32),
        PcOp::Alloc { .. } => match result_of.get(&inst) {
            Some(v) => Class::FreshObject(*v),
            None => Class::Unknown,
        },
        PcOp::AllocArray { .. } => match result_of.get(&inst) {
            Some(v) => Class::FreshArray(*v),
            None => Class::Unknown,
        },
        PcOp::ArrayLength { arr } => Class::LenRead(*arr),
        PcOp::LoadElem { arr, .. } => Class::ElemRead(*arr),
        PcOp::StoreElem { arr, .. } => Class::ElemWrite(*arr),
        PcOp::TypedArrayLoad { arr, .. } => Class::BufRead(*arr),
        PcOp::TypedArrayStore { arr, .. } => Class::BufWrite(*arr),
        PcOp::GetProp { obj, .. } => Class::DynRead(*obj),
        PcOp::SetProp { obj, .. } => Class::DynWrite(*obj),
        PcOp::Call { .. } => Class::CallWrite,
        PcOp::Throw { .. } | PcOp::Other => Class::Unknown,
        _ => Class::Unknown,
    }
}

/// Re-derive one instruction's memory event from the op alone (independent of
/// [`derive_memory_events`]).
fn reverify_event(
    inst: InstId,
    block: BlockId,
    op: &PcOp,
    result_of: &HashMap<InstId, ValueId>,
    effects: &HashMap<InstId, EffectSummary>,
    facts: &FactSet,
) -> MemEvent {
    if facts.memory_dependence_free(inst) {
        return MemEvent::default();
    }
    let mut ev = MemEvent {
        block,
        ..MemEvent::default()
    };
    match class_of(op, result_of, inst) {
        Class::FieldRead(b, o) => ev.reads.push(MemLoc::ObjectField { base: b, offset: o }),
        Class::FieldWrite(b, o) => ev.writes.push(MemLoc::ObjectField { base: b, offset: o }),
        Class::DynRead(b) => ev.reads.push(MemLoc::ObjectAllFields { base: b }),
        Class::DynWrite(b) => ev.writes.push(MemLoc::ObjectAllFields { base: b }),
        Class::ElemRead(b) => ev.reads.push(MemLoc::ArrayElements { base: b }),
        Class::ElemWrite(b) => {
            ev.writes.push(MemLoc::ArrayElements { base: b });
            ev.writes.push(MemLoc::ArrayLength { base: b });
        }
        Class::LenRead(b) => ev.reads.push(MemLoc::ArrayLength { base: b }),
        Class::BufRead(b) => ev.reads.push(MemLoc::TypedArrayBuffer { base: b }),
        Class::BufWrite(b) => ev.writes.push(MemLoc::TypedArrayBuffer { base: b }),
        Class::FreshObject(b) => ev.writes.push(MemLoc::ObjectAllFields { base: b }),
        Class::FreshArray(b) => {
            ev.writes.push(MemLoc::ObjectAllFields { base: b });
            ev.writes.push(MemLoc::ArrayElements { base: b });
            ev.writes.push(MemLoc::ArrayLength { base: b });
        }
        Class::CallRead => {
            // Reads are whatever the summary claims; a missing summary is Top.
            match effects.get(&inst) {
                None => ev.top_read = true,
                Some(e) if e.reads.is_top() => ev.top_read = true,
                Some(e) => {
                    for l in e.reads.iter() {
                        locs_from_location(l, &mut ev.reads);
                    }
                }
            }
        }
        Class::CallWrite => match effects.get(&inst) {
            None => {
                ev.top_clobber = true;
                ev.top_read = true;
            }
            Some(e) => {
                if e.is_observable() || e.writes.is_top() {
                    ev.top_clobber = true;
                } else {
                    for l in e.writes.iter() {
                        locs_from_location(l, &mut ev.writes);
                    }
                    if ev.writes.iter().any(|l| *l == MemLoc::Top) {
                        ev.top_clobber = true;
                        ev.writes.clear();
                    }
                }
                if e.reads.is_top() {
                    ev.top_read = true;
                } else {
                    for l in e.reads.iter() {
                        locs_from_location(l, &mut ev.reads);
                    }
                    if ev.reads.iter().any(|l| *l == MemLoc::Top) {
                        ev.top_read = true;
                        ev.reads.clear();
                    }
                }
            }
        },
        Class::Unknown => {
            ev.top_clobber = true;
            ev.top_read = true;
        }
    }
    ev
}

/// Resolve an overlay version to the set of defining sites it stands for.
fn resolve_sites(
    ov: &MemorySsaOverlay,
    v: MemVersionId,
    out: &mut BTreeSet<DefSite>,
    seen: &mut BTreeSet<MemVersionId>,
) -> bool {
    if !seen.insert(v) {
        // A φ cycle with no concrete def: sound (nothing dominates it), and
        // reported by the φ-operand checks below.
        return true;
    }
    let Some(ver) = ov.version(v) else { return false };
    match ver.kind {
        MemVersionKind::Entry => {
            out.insert(DefSite::Entry);
            true
        }
        MemVersionKind::Def(i) => {
            out.insert(DefSite::Inst(i));
            true
        }
        MemVersionKind::Phi(id) => match ov.phi(id) {
            None => false,
            Some(p) => p
                .operands
                .values()
                .all(|&o| resolve_sites(ov, o, out, seen)),
        },
    }
}

fn sites_of(ov: &MemorySsaOverlay, v: MemVersionId) -> Option<BTreeSet<DefSite>> {
    let mut out = BTreeSet::new();
    let mut seen = BTreeSet::new();
    if resolve_sites(ov, v, &mut out, &mut seen) {
        Some(out)
    } else {
        None
    }
}

/// Independently verify an overlay (BASELINE Phase 4.4, finding F3).
///
/// This function shares **no** graph-construction code with
/// [`build_memory_ssa`]: it re-derives the events from the ops through a
/// category table, re-derives the reaching definitions as a monotone
/// set-valued worklist fixpoint, and then cross-checks every use, every φ
/// operand against the live predecessor edges, every def-use chain, and
/// every fact the overlay leaned on. A tampered overlay is rejected.
pub fn verify_memory_ssa(
    func: &PcssaFunction,
    cfg: &Cfg,
    effects: &HashMap<InstId, EffectSummary>,
    facts: &FactSet,
    ov: &MemorySsaOverlay,
) -> Result<(), MemorySsaError> {
    if !ov.stats.converged {
        return Err(MemorySsaError::NotConverged {
            passes: ov.stats.passes,
        });
    }

    // ---- 1. independent event re-derivation -------------------------
    let mut result_of: HashMap<InstId, ValueId> = HashMap::new();
    for (&v, d) in &func.value_defs {
        if let Some(i) = d.as_instruction() {
            result_of.insert(i, v);
        }
    }
    let mut events: BTreeMap<InstId, MemEvent> = BTreeMap::new();
    for (&b, insts) in &func.blocks {
        for &inst in insts {
            let Some(op) = func.op(inst) else { continue };
            if !is_memory_op(op) && !matches!(op, PcOp::Other) {
                continue;
            }
            let ev = reverify_event(inst, b, op, &result_of, effects, facts);
            if !ev.is_empty() {
                events.insert(inst, ev);
            }
        }
    }
    // Every event location must be tracked by the overlay.
    let tracked: BTreeSet<MemLoc> = ov.locations.iter().copied().collect();
    for (inst, ev) in &events {
        for l in ev.reads.iter().chain(ev.writes.iter()) {
            if !tracked.contains(l) {
                return Err(MemorySsaError::UntrackedLocation {
                    inst: *inst,
                    loc: *l,
                });
            }
        }
    }
    // The overlay must not have invented events the ops do not support.
    for (inst, ev) in &ov.events {
        let Some(mine) = events.get(inst) else {
            return Err(MemorySsaError::MissingEvent { inst: *inst });
        };
        if mine.reads != ev.reads || mine.writes != ev.writes {
            return Err(MemorySsaError::UntrackedLocation {
                inst: *inst,
                loc: MemLoc::Top,
            });
        }
    }
    for inst in events.keys() {
        if !ov.events.contains_key(inst) {
            return Err(MemorySsaError::MissingEvent { inst: *inst });
        }
    }

    // ---- 2. independent reaching-definition fixpoint ----------------
    // `in`/`out` map (block, location) → the set of defining sites. Sets only
    // grow, so the worklist terminates; it is a different algorithm from the
    // builder's version-keyed RPO iteration and works on different data.
    let locs: Vec<MemLoc> = ov.locations.to_vec();
    let n = cfg.block_count();
    let mut inn: BTreeMap<(BlockId, MemLoc), BTreeSet<DefSite>> = BTreeMap::new();
    let mut out: BTreeMap<(BlockId, MemLoc), BTreeSet<DefSite>> = BTreeMap::new();
    let entry_sites: BTreeSet<DefSite> = [DefSite::Entry].into_iter().collect();
    for l in &locs {
        inn.insert((func.entry, *l), entry_sites.clone());
        out.insert((func.entry, *l), entry_sites.clone());
    }
    let order = reverse_post_order(cfg, func.entry);
    // Every block, reachable or not: an unreachable block still gets a
    // (conservative) join, and the builder analyses it too, so the two
    // derivations must agree about it.
    let reachable: BTreeSet<BlockId> = order.iter().copied().collect();
    let mut all_order = order.clone();
    for i in 0..n {
        let b = BlockId(i);
        if !reachable.contains(&b) {
            all_order.push(b);
        }
    }
    let preds_of: BTreeMap<BlockId, Vec<(EdgeId, BlockId)>> = all_order
        .iter()
        .map(|&b| {
            let ps: Vec<(EdgeId, BlockId)> = cfg
                .predecessors(b)
                .filter_map(|e| cfg.edge(e).map(|ed| (e, ed.source)))
                .collect();
            (b, ps)
        })
        .collect();

    let mut changed = true;
    let mut guard = 0u32;
    while changed {
        changed = false;
        guard += 1;
        if guard > (n as u32) + 8 {
            // Pathological CFG: refuse rather than loop forever.
            return Err(MemorySsaError::NotConverged { passes: guard });
        }
        for &b in &all_order {
            let preds = preds_of.get(&b).map(|v| v.as_slice()).unwrap_or(&[]);
            // Join at block entry.
            let mut entry_cur: BTreeMap<MemLoc, BTreeSet<DefSite>> = BTreeMap::new();
            for l in &locs {
                let mut s = BTreeSet::new();
                if b == func.entry || preds.is_empty() {
                    s.insert(DefSite::Entry);
                } else {
                    for (_, src) in preds {
                        if let Some(o) = out.get(&(*src, *l)) {
                            s.extend(o.iter().copied());
                        } else {
                            s.insert(DefSite::Entry);
                        }
                    }
                }
                entry_cur.insert(*l, s);
            }
            // Transfer over the block's instructions.
            let mut cur = entry_cur.clone();
            for &inst in func.block_insts(b) {
                let Some(ev) = events.get(&inst) else { continue };
                if ev.top_clobber {
                    for l in &locs {
                        cur.insert(*l, [DefSite::Inst(inst)].into_iter().collect());
                    }
                } else {
                    for l in &ev.writes {
                        for q in &locs {
                            // The same fact-gated relation the builder used,
                            // re-applied here from the independently derived
                            // event set.
                            if def_affects(facts, l, q) {
                                cur.insert(*q, [DefSite::Inst(inst)].into_iter().collect());
                            }
                        }
                    }
                }
            }
            for l in &locs {
                let slot = (b, *l);
                let prev_in = inn.get(&slot).cloned().unwrap_or_default();
                let prev_out = out.get(&slot).cloned().unwrap_or_default();
                if prev_in != entry_cur[l] || prev_out != cur[l] {
                    changed = true;
                }
                inn.insert(slot, entry_cur[l].clone());
                out.insert(slot, cur[l].clone());
            }
        }
    }

    // ---- 3. φ placement and operands --------------------------------
    let live_preds: BTreeMap<BlockId, Vec<(EdgeId, BlockId)>> = all_order
        .iter()
        .map(|&b| {
            let ps: Vec<(EdgeId, BlockId)> = cfg
                .predecessors(b)
                .filter_map(|e| cfg.edge(e).map(|ed| (e, ed.source)))
                .collect();
            (b, ps)
        })
        .collect();
    let mut expected_phis: BTreeSet<(BlockId, MemLoc)> = BTreeSet::new();
    for &b in &all_order {
        let preds = live_preds.get(&b).map(|v| v.as_slice()).unwrap_or(&[]);
        if b == func.entry || preds.len() < 2 {
            continue;
        }
        for l in &locs {
            let sets: Vec<&BTreeSet<DefSite>> = preds
                .iter()
                .map(|(_, src)| out.get(&(*src, *l)).unwrap_or(&entry_sites))
                .collect();
            if sets.iter().any(|s| **s != *sets[0]) {
                expected_phis.insert((b, *l));
            }
        }
    }
    let actual_phis: BTreeSet<(BlockId, MemLoc)> =
        ov.phis.values().map(|p| (p.block, p.loc)).collect();
    for key in expected_phis.difference(&actual_phis) {
        return Err(MemorySsaError::MissingPhi {
            block: key.0,
            loc: key.1,
        });
    }
    for key in actual_phis.difference(&expected_phis) {
        return Err(MemorySsaError::SpuriousPhi {
            block: key.0,
            loc: key.1,
        });
    }
    for p in ov.phis.values() {
        let preds = live_preds.get(&p.block).map(|v| v.as_slice()).unwrap_or(&[]);
        let live: BTreeSet<EdgeId> = preds.iter().map(|(e, _)| *e).collect();
        let named: BTreeSet<EdgeId> = p.operands.keys().copied().collect();
        for e in live.difference(&named) {
            return Err(MemorySsaError::PhiMissingOperand { phi: p.id, edge: *e });
        }
        for e in named.difference(&live) {
            return Err(MemorySsaError::PhiExtraOperand { phi: p.id, edge: *e });
        }
        for (e, src) in preds {
            let Some(&v) = p.operands.get(e) else { continue };
            let Some(found) = sites_of(ov, v) else {
                return Err(MemorySsaError::UnknownPhiOperand {
                    phi: p.id,
                    edge: *e,
                    version: v,
                });
            };
            let expected = out
                .get(&(*src, p.loc))
                .cloned()
                .unwrap_or_else(|| entry_sites.clone());
            if expected != found {
                return Err(MemorySsaError::PhiOperandMismatch {
                    phi: p.id,
                    edge: *e,
                    expected,
                    found,
                });
            }
        }
    }

    // ---- 4. uses: reaching set, dominance, def-use chains -----------
    // Index of each instruction inside its block (for "defined before use").
    let mut pos: HashMap<InstId, usize> = HashMap::new();
    for insts in func.blocks.values() {
        for (i, &inst) in insts.iter().enumerate() {
            pos.insert(inst, i);
        }
    }
    // The set of uses each version claims.
    let mut claimed: BTreeMap<MemVersionId, BTreeSet<MemSsaUseId>> = BTreeMap::new();
    for u in ov.uses() {
        claimed.entry(u.version).or_default().insert(u.id);
    }
    for (v, want) in &claimed {
        let got: BTreeSet<MemSsaUseId> = ov.def_use_chain(*v).iter().copied().collect();
        if &got != want {
            let missing: Vec<MemSsaUseId> = want.difference(&got).copied().collect();
            let extra: Vec<MemSsaUseId> = got.difference(want).copied().collect();
            return Err(MemorySsaError::DefUseChainMismatch {
                version: *v,
                missing,
                extra,
            });
        }
    }
    for (v, chain) in ov
        .use_chains
        .iter()
        // An empty chain claims nothing, so a leftover empty key is not a
        // defect; only a *non-empty* chain for a version no use reads is.
        .filter(|(v, chain)| !chain.is_empty() && !claimed.contains_key(*v))
    {
        return Err(MemorySsaError::DefUseChainMismatch {
            version: *v,
            missing: Vec::new(),
            extra: chain.clone(),
        });
    }

    for u in ov.uses() {
        let Some(ver) = ov.version(u.version) else {
            return Err(MemorySsaError::UnknownVersion {
                use_id: u.id,
                version: u.version,
            });
        };
        let Some(found) = sites_of(ov, u.version) else {
            return Err(MemorySsaError::UnknownVersion {
                use_id: u.id,
                version: u.version,
            });
        };
        // The instruction must actually read this location.
        let Some(ev) = events.get(&u.inst) else {
            return Err(MemorySsaError::UseNotReadByInst {
                use_id: u.id,
                inst: u.inst,
                loc: u.loc,
            });
        };
        if !ev.reads.contains(&u.loc) {
            return Err(MemorySsaError::UseNotReadByInst {
                use_id: u.id,
                inst: u.inst,
                loc: u.loc,
            });
        }
        // Independently derived reaching set at the use point.
        let b = ov
            .inst_block(u.inst)
            .ok_or(MemorySsaError::MissingEvent { inst: u.inst })?;
        let mut expected: BTreeSet<DefSite> = inn
            .get(&(b, u.loc))
            .cloned()
            .unwrap_or_else(|| entry_sites.clone());
        let upos = *pos.get(&u.inst).unwrap_or(&usize::MAX);
        for &inst in func.block_insts(b) {
            if *pos.get(&inst).unwrap_or(&usize::MAX) >= upos {
                continue;
            }
            let Some(ev2) = events.get(&inst) else { continue };
            if ev2.top_clobber {
                expected = [DefSite::Inst(inst)].into_iter().collect();
            } else {
                for l in &ev2.writes {
                    if def_affects(facts, l, &u.loc) {
                        expected = [DefSite::Inst(inst)].into_iter().collect();
                    }
                }
            }
        }
        if expected != found {
            return Err(MemorySsaError::StaleVersion {
                use_id: u.id,
                inst: u.inst,
                loc: u.loc,
                expected,
                found,
            });
        }
        // Dominance. A φ-version is *allowed* to merge defs that do not dominate
        // the use — that is what a φ is for — so the check is per version
        // kind, not per resolved def site:
        //
        // * `Entry` is the ambient state, always available;
        // * a concrete `Def(i)` must dominate the use (a single def that
        //   reaches a use must be on every path to it);
        // * a `Phi(p)` at block `P` must have `P` dominate the use's block
        //   (or be that block: φs execute before the block's instructions).
        //   Its operands are checked separately against the independently
        //   derived predecessor exit sets, which is what makes a φ at a
        //   non-dominating join sound.
        match ver.kind {
            MemVersionKind::Entry => {}
            MemVersionKind::Def(d) => {
                let db = ov.inst_block(d).unwrap_or(func.entry);
                let ok = if db == b {
                    *pos.get(&d).unwrap_or(&usize::MAX) < upos
                } else {
                    dominates(&ov.idom, db, b)
                };
                if !ok {
                    return Err(MemorySsaError::VersionNotDominating {
                        use_id: u.id,
                        inst: u.inst,
                        def: d,
                    });
                }
            }
            MemVersionKind::Phi(pid) => {
                let pb = ov.phi(pid).map(|p| p.block).unwrap_or(func.entry);
                let ok = pb == b || dominates(&ov.idom, pb, b);
                if !ok {
                    return Err(MemorySsaError::PhiNotDominating {
                        use_id: u.id,
                        inst: u.inst,
                        phi_block: pb,
                    });
                }
            }
        }
    }

    // ---- 5. every fact the overlay leaned on must be admissible -----
    for f in ov.facts.admitted() {
        let doms = DominatorTree::from_idom(ov.idom.clone());
        let ctx = WitnessContext::new(func, effects, &doms);
        if let Err(e) = check_fact(f, &ctx) {
            return Err(MemorySsaError::FactNotAdmitted {
                fact: f.clone(),
                reason: e.to_string(),
            });
        }
    }
    // The overlay must not have silently dropped a fact the caller admitted.
    if ov.facts.admitted().len() != facts.admitted().len() {
        return Err(MemorySsaError::FactSetMismatch {
            overlay: ov.facts.admitted().len(),
            caller: facts.admitted().len(),
        });
    }

    // ---- 6. every NoAlias answer must be backed ---------------------
    for a in &ov.locations {
        for b in &ov.locations {
            if let AliasVerdict::NoAlias(NoAliasBasis::WitnessedFact { a: x, b: y }) =
                ov.alias_verdict(a, b)
            {
                if !facts.no_alias(x, y) {
                    return Err(MemorySsaError::UnbackedNoAlias { a: *a, b: *b });
                }
            }
        }
    }

    Ok(())
}

// =====================================================================
// DORADD Phase 1 — the footprint producer and the invalidation relation
//
// The producer (`derive_footprint`) turns one op plus its *admitted*
// facts into an explicit read/write footprint. The independent verifier
// (`verify::doradd0::verify_footprints`) re-derives the same table and
// rejects a mismatch — a valid footprint is not automatically a valid
// disjointness claim (finding F3).
//
// The invalidation relation (`footprint_def_affects` /
// `footprint_kills_fact`) is what the coarse location model could not
// express: a write to lease interval A does not kill `StableBacking` of
// the same lease, nor any witnessed `NoAlias`, and does not reach a read
// of a disjoint interval of the same lease. Every unproven case fails
// closed to the coarse answer.
// =====================================================================

use super::effects::{
    check_footprint_well_formed, Footprint, FootprintRegion, FootprintTable, LeaseInterval,
};
use super::ops::PcConst;
use super::value::ValueDefinition;

impl FactSet {
    /// Is `Fact::NonNull(v)` admitted?
    pub fn non_null(&self, v: ValueId) -> bool {
        self.admitted
            .iter()
            .any(|f| matches!(f, Fact::NonNull(x) if *x == v))
    }

    /// Is `Fact::ExactInteger(v)` admitted?
    pub fn exact_integer(&self, v: ValueId) -> bool {
        self.admitted
            .iter()
            .any(|f| matches!(f, Fact::ExactInteger(x) if *x == v))
    }

    /// Is `Fact::StableBacking(v)` admitted?
    pub fn stable_backing(&self, v: ValueId) -> bool {
        self.admitted
            .iter()
            .any(|f| matches!(f, Fact::StableBacking(x) if *x == v))
    }

    /// Admit exactly those `facts` the IR witnesses, against a caller
    /// supplied witness context (the Cfg-free form of [`FactSet::admit_all`],
    /// for callers that already hold a [`WitnessContext`]).
    pub fn admit_checked(facts: &[Fact], ctx: &WitnessContext) -> Self {
        let mut set = Self::default();
        for f in facts {
            match check_fact(f, ctx) {
                Ok(()) => set.admit(f),
                Err(e) => set.rejected.push((f.clone(), e.to_string())),
            }
        }
        set
    }
}

/// The element size in bytes of a typed-array kind tag. `None` for an
/// unknown tag: the caller must fail closed rather than guess a width.
fn typed_elem_size(kind: &str) -> Option<u64> {
    match kind {
        "I8" | "U8" | "U8C" => Some(1),
        "I16" | "U16" => Some(2),
        "I32" | "U32" | "F32" => Some(4),
        "I64" | "U64" | "F64" => Some(8),
        _ => None,
    }
}

/// The kind tag proven for `arr` by a `TypedArrayKind` op in `func`.
///
/// The op is IR structure both the producer and the verifier read, the
/// same way the codegen reads it for the access width; the *proof*
/// burden (non-null, exact integer, bounds, stability) stays on the
/// admitted facts.
fn typed_kind_of(func: &PcssaFunction, arr: ValueId) -> Option<&'static str> {
    func.insts.values().find_map(|op| match op {
        PcOp::TypedArrayKind { arr: a, kind } if *a == arr => Some(*kind),
        _ => None,
    })
}

/// The static key id a property-key value provably denotes: an integer
/// constant. A string key, a dynamic value or anything else is not a
/// static key — the caller fails closed to the whole object.
fn static_key_of(func: &PcssaFunction, key: ValueId) -> Option<u32> {
    let inst = match func.value_defs.get(&key)? {
        ValueDefinition::Instruction(i) => *i,
        _ => return None,
    };
    match func.op(inst)? {
        PcOp::Const { val: PcConst::Int(k) } => u32::try_from(*k).ok(),
        _ => None,
    }
}

/// The result value an instruction defines, if any.
fn result_of(func: &PcssaFunction, inst: InstId) -> Option<ValueId> {
    func.value_defs.iter().find_map(|(&v, d)| match d {
        ValueDefinition::Instruction(i) if *i == inst => Some(v),
        _ => None,
    })
}

/// The proven element-index interval of `idx`, normalized to the
/// half-open form `[lo, hi)`, from the admitted `IntRange` (inclusive)
/// and `InBounds` (half-open) facts. `None` when nothing admitted bounds
/// it, or when the proven range is not a valid element range (a negative
/// index is a property key, not an element).
fn index_bounds_of(facts: &FactSet, idx: ValueId) -> Option<(u64, u64)> {
    let mut lo: Option<u64> = None;
    let mut hi: Option<u64> = None;
    for f in facts.admitted() {
        let (l, h) = match f {
            // Inclusive [lo, hi] → half-open [lo, hi + 1).
            Fact::IntRange(v, l, h) if *v == idx => {
                if *l < 0 || *h < 0 {
                    // A negative bound is not an element index.
                    return None;
                }
                (*l as u64, (*h as u64).saturating_add(1))
            }
            // Already half-open [lo, hi).
            Fact::InBounds(v, l, h) if *v == idx => (*l, *h),
            _ => continue,
        };
        if l >= h {
            continue; // an empty interval bounds nothing
        }
        lo = Some(lo.map_or(l, |x| x.min(l)));
        hi = Some(hi.map_or(h, |x| x.max(h)));
    }
    match (lo, hi) {
        (Some(l), Some(h)) if l < h => Some((l, h)),
        _ => None,
    }
}

/// The byte interval a typed-array access at `idx` touches, from the
/// admitted facts and the kind op. `None` — and therefore the unknown
/// footprint — unless non-null, exact-integer, proven bounds and a known
/// element size are all present, and no multiplication overflows.
fn typed_byte_interval(
    func: &PcssaFunction,
    arr: ValueId,
    idx: ValueId,
    facts: &FactSet,
) -> Option<(u64, u64)> {
    if !facts.non_null(arr) || !facts.exact_integer(idx) {
        return None;
    }
    let size = typed_elem_size(typed_kind_of(func, arr)?)?;
    let (lo, hi) = index_bounds_of(facts, idx)?;
    // Byte extent [lo * size, hi * size): overflow-safe at every step.
    let start = lo.checked_mul(size)?;
    let end = hi.checked_mul(size)?;
    if start >= end {
        return None;
    }
    Some((start, end))
}

/// Derive one instruction's footprint from its op and the *admitted*
/// facts only (the DORADD Phase-1 producer).
///
/// Fail-closed rules:
///
/// * an op whose effect summary is observable, throwing, safepointing or
///   whose write set is `Top` — and any op with no summary at all — has
///   the **unknown** footprint (a callback return can consume a stale
///   assumption; finding F1);
/// * a typed-array access gets a byte interval only with `NonNull`,
///   `ExactInteger`, proven index bounds and a known element size;
/// * a dynamic property key is the whole object (`PropsAll`), never a
///   guessed key set;
/// * a property *write* narrows to one static key only when the property
///   is proven to be an existing own data property (a write that creates
///   a property can allocate a new slot anywhere in the object);
/// * an interval whose arithmetic overflows is unknown, never wrapped.
pub fn derive_footprint(
    func: &PcssaFunction,
    inst: InstId,
    op: &PcOp,
    effects: &HashMap<InstId, EffectSummary>,
    facts: &FactSet,
    epoch: u64,
) -> Footprint {
    // ---- the effect gate ----
    match effects.get(&inst) {
        Some(e) => {
            if e.is_observable() || e.may_throw || e.may_safepoint || e.writes.is_top() {
                return Footprint::unknown();
            }
        }
        None => return Footprint::unknown(),
    }
    // A proven-pure instruction touches no memory.
    if facts.memory_dependence_free(inst) {
        return Footprint::pure(epoch);
    }
    match op {
        // ---- typed arrays: a byte interval of the backing lease ----
        PcOp::TypedArrayLoad { arr, idx } | PcOp::TypedArrayStore { arr, idx, .. } => {
            let Some((start, end)) = typed_byte_interval(func, *arr, *idx, facts) else {
                return Footprint::unknown();
            };
            let mut reads = BTreeSet::new();
            let mut writes = BTreeSet::new();
            // The access observes the lease metadata: a detach/resize
            // between the def and the use invalidates it.
            reads.insert(FootprintRegion::LeaseMeta { base: *arr });
            let interval =
                FootprintRegion::Lease(LeaseInterval { base: *arr, start, end });
            if matches!(op, PcOp::TypedArrayStore { .. }) {
                writes.insert(interval);
            } else {
                reads.insert(interval);
            }
            Footprint::known(reads, writes, epoch)
        }
        // ---- JS array elements: an element-index interval ----
        PcOp::LoadElem { arr, idx } | PcOp::StoreElem { arr, idx, .. } => {
            let Some((lo, hi)) = index_bounds_of(facts, *idx) else {
                return Footprint::unknown();
            };
            let mut reads = BTreeSet::new();
            let mut writes = BTreeSet::new();
            let meta = FootprintRegion::LeaseMeta { base: *arr };
            let range = FootprintRegion::Elems { base: *arr, lo, hi };
            // An element access observes the length (an out-of-bounds read
            // yields `undefined`; a store can grow it).
            reads.insert(meta.clone());
            if matches!(op, PcOp::StoreElem { .. }) {
                writes.insert(range);
                writes.insert(meta);
            } else {
                reads.insert(range);
            }
            Footprint::known(reads, writes, epoch)
        }
        // ---- fixed-offset field accesses ----
        PcOp::Load { addr, offset } => {
            let Some(offset) = u32::try_from(*offset).ok() else {
                return Footprint::unknown();
            };
            let mut reads = BTreeSet::new();
            reads.insert(FootprintRegion::Field { base: *addr, offset });
            Footprint::known(reads, BTreeSet::new(), epoch)
        }
        PcOp::Store { addr, offset, .. } => {
            let Some(offset) = u32::try_from(*offset).ok() else {
                return Footprint::unknown();
            };
            let mut writes = BTreeSet::new();
            writes.insert(FootprintRegion::Field { base: *addr, offset });
            Footprint::known(BTreeSet::new(), writes, epoch)
        }
        // ---- property reads: a static key, or the whole object ----
        PcOp::GetProp { obj, key } => {
            let region = match static_key_of(func, *key) {
                Some(k) => FootprintRegion::Prop { base: *obj, key: k },
                None => FootprintRegion::PropsAll { base: *obj },
            };
            let mut reads = BTreeSet::new();
            reads.insert(region);
            Footprint::known(reads, BTreeSet::new(), epoch)
        }
        // ---- property writes: one proven own slot, or the whole object ----
        PcOp::SetProp { obj, key, .. } => {
            let region = match static_key_of(func, *key) {
                Some(k)
                    if facts
                        .admitted()
                        .iter()
                        .any(|f| matches!(f, Fact::OwnDataProperty(v, pk)
                            if *v == *obj && matches!(pk, super::effects::PropertyKey::Static(x) if *x == k))) =>
                {
                    FootprintRegion::Prop { base: *obj, key: k }
                }
                _ => FootprintRegion::PropsAll { base: *obj },
            };
            let mut writes = BTreeSet::new();
            writes.insert(region);
            Footprint::known(BTreeSet::new(), writes, epoch)
        }
        // ---- allocations: the fresh object's own storage ----
        PcOp::Alloc { .. } | PcOp::AllocArray { .. } => {
            let Some(v) = result_of(func, inst) else {
                return Footprint::unknown();
            };
            let mut writes = BTreeSet::new();
            writes.insert(FootprintRegion::PropsAll { base: v });
            writes.insert(FootprintRegion::LeaseMeta { base: v });
            if matches!(op, PcOp::AllocArray { .. }) {
                writes.insert(FootprintRegion::Elems { base: v, lo: 0, hi: u64::MAX });
            }
            Footprint::known(BTreeSet::new(), writes, epoch)
        }
        // ---- the array length: the lease metadata ----
        PcOp::ArrayLength { arr } => {
            let mut reads = BTreeSet::new();
            reads.insert(FootprintRegion::LeaseMeta { base: *arr });
            Footprint::known(reads, BTreeSet::new(), epoch)
        }
        // ---- pure arithmetic / constants / control flow ----
        PcOp::Const { .. }
        | PcOp::Param { .. }
        | PcOp::Phi { .. }
        | PcOp::TypedArrayKind { .. }
        | PcOp::Add { .. }
        | PcOp::Sub { .. }
        | PcOp::Mul { .. }
        | PcOp::Div { .. }
        | PcOp::Mod { .. }
        | PcOp::Neg { .. }
        | PcOp::Eq { .. }
        | PcOp::Ne { .. }
        | PcOp::Lt { .. }
        | PcOp::Le { .. }
        | PcOp::Gt { .. }
        | PcOp::Ge { .. }
        | PcOp::Branch { .. }
        | PcOp::Jump { .. }
        | PcOp::Return { .. } => Footprint::pure(epoch),
        // ---- everything else (calls, throws, traps, unmodeled ops): fail closed ----
        PcOp::Call { .. }
        | PcOp::Throw { .. }
        | PcOp::CheckedAdd { .. }
        | PcOp::CheckedMul { .. }
        | PcOp::Other => Footprint::unknown(),
    }
}

/// Derive the footprint table of a whole function (the producer).
///
/// Every instruction gets an entry; a malformed entry is widened to the
/// unknown footprint rather than shipped.
pub fn derive_footprints(
    func: &PcssaFunction,
    effects: &HashMap<InstId, EffectSummary>,
    facts: &FactSet,
    epoch: u64,
) -> FootprintTable {
    let mut table = FootprintTable::new();
    for insts in func.blocks.values() {
        for &inst in insts {
            let Some(op) = func.op(inst) else { continue };
            let fp = derive_footprint(func, inst, op, effects, facts, epoch);
            let fp = match check_footprint_well_formed(inst, &fp) {
                Ok(()) => fp,
                Err(_) => Footprint::unknown(),
            };
            table.insert(inst, fp);
        }
    }
    table
}

/// Does the def at `def_inst` affect a read at `query_inst`?
///
/// The DORADD Phase-1 invalidation relation. Fail-closed: `true` — the
/// def affects the query — unless *both* footprints are known and the
/// def's write regions are proved disjoint from the query's read
/// regions. A missing or unknown footprint on either side falls back to
/// the coarse answer, so an incomplete table can only ever be
/// conservative.
pub fn footprint_def_affects(
    facts: &FactSet,
    footprints: &FootprintTable,
    def_inst: InstId,
    query_inst: InstId,
) -> bool {
    let (Some(def_fp), Some(query_fp)) =
        (footprints.get(def_inst), footprints.get(query_inst))
    else {
        return true;
    };
    if def_fp.is_unknown() || query_fp.is_unknown() {
        return true;
    }
    def_fp.write_kills_read(query_fp, &|a, b| facts.no_alias(a, b))
}

/// Does the write footprint of `def_inst` kill `fact`?
///
/// The fact-invalidation rule the coarse location model could not
/// express. Fail-closed: `true` unless the footprint *proves* the write
/// cannot have touched the fact's subject.
///
/// * `NoAlias(a, b)` — object identity is immutable in SSA: `a` and `b`
///   keep denoting the objects their unique definitions produced, and
///   two distinct objects never merge, so no memory write can invalidate
///   a witnessed non-alias pair. Only an unknown write footprint kills it.
/// * `StableBacking(v)` — the backing's *lifetime* is touched only by a
///   metadata write (a detach / resize / free surfaces as one) or a
///   property write (which can be a `length` write). A write to the
///   lease's data bytes does not destabilize it: the admission win.
/// * value and shape facts about `v` — killed by any write region rooted
///   at `v` (a field write can change the shape), matching the coarse
///   rule's cover test.
/// * instruction facts (`MemoryDependenceFree`, `FPReassoc`) — not
///   location-killed.
pub fn footprint_kills_fact(
    facts: &FactSet,
    footprints: &FootprintTable,
    def_inst: InstId,
    fact: &Fact,
) -> bool {
    let Some(fp) = footprints.get(def_inst) else {
        return true; // no footprint: fail closed
    };
    if fp.is_unknown() {
        return true;
    }
    let no_alias = |a: ValueId, b: ValueId| facts.no_alias(a, b);
    match fact {
        Fact::NoAlias(..) => false,
        Fact::StableBacking(v) => {
            fp.kills_region(&FootprintRegion::LeaseMeta { base: *v }, &no_alias)
        }
        Fact::NonNull(v)
        | Fact::ValueType(v, _)
        | Fact::ExactInteger(v)
        | Fact::IntRange(v, ..)
        | Fact::ShapeFact(v, _)
        | Fact::OwnDataProperty(v, _)
        | Fact::PrototypeFact(v, _)
        | Fact::InBounds(v, ..)
        | Fact::NoEscape(v)
        | Fact::NoCapture(v)
        | Fact::IdentityPreserved(v)
        | Fact::CallTarget(v, _)
        | Fact::Aligned(v, _) => fp.writes.iter().any(|w| w.base() == Some(*v)),
        Fact::MemoryDependenceFree(_) | Fact::FPReassoc(_) => false,
    }
}

/// The refusal-category counts the DORADD Phase-1 experiment measures:
/// the coarse location relation (the "before") against the footprint
/// relation (the "after"), over one function.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FootprintRefusalStats {
    /// (def, use) candidate pairs examined: the def writes, the use reads.
    pub pairs: u64,
    /// Pairs the coarse location relation kills.
    pub coarse_kills: u64,
    /// Pairs the *fact-blind* structural relation kills (no `NoAlias`
    /// sharpening) — the refusal-level baseline: what a consumer that
    /// cannot see the witnesses (the T5 dependence analysis, the SPP
    /// schedule gate's `can_commute`) refuses on.
    pub structural_kills: u64,
    /// Pairs the footprint relation kills.
    pub footprint_kills: u64,
    /// Pairs the coarse relation kills but the footprint relation proves
    /// disjoint (the spurious kills removed).
    pub sharpened_pairs: u64,
    /// Of those, the pairs whose def and use share no base value — the
    /// `UnprovenNonAlias` refusal category (different SSA bases with no
    /// witness visible to the coarse relation).
    pub unproven_cross_base_sharpened: u64,
    /// (def, fact) pairs the coarse location-cover rule kills.
    pub coarse_fact_kills: u64,
    /// (def, fact) pairs the footprint rule kills.
    pub footprint_fact_kills: u64,
    /// (def, fact) pairs the coarse rule kills but the footprint rule
    /// keeps alive (`StableBacking` / `NoAlias` survivors).
    pub fact_kills_removed: u64,
    /// Pairs the footprint relation kills but the coarse relation does
    /// not. This must always be **0**: the footprint regions are
    /// refinements of the coarse locations, so the footprint relation can
    /// only ever remove kills, never add them. A non-zero count is a
    /// soundness bug in the derivation, not a precision win.
    pub unsound_pairs: u64,
    /// Instructions whose footprint is unknown (fail-closed count).
    pub unknown_footprints: u64,
    /// Instructions with a known footprint.
    pub known_footprints: u64,
}

/// The shipped coarse fact-invalidation rule, mirrored for measurement:
/// a def kills `fact` when one of its write *locations* covers the fact's
/// subject (mirrors `opt::t1_numeric::fact_killed_by` over `Location`).
/// A `Top` clobber covers everything.
fn coarse_location_cover_kills_fact(ev: &MemEvent, fact: &Fact) -> bool {
    if ev.top_clobber {
        return true;
    }
    let covers = |v: ValueId| {
        ev.writes.iter().any(|l| match l {
            MemLoc::ObjectField { base: x, .. }
            | MemLoc::ObjectAllFields { base: x }
            | MemLoc::ArrayElements { base: x }
            | MemLoc::ArrayLength { base: x }
            | MemLoc::TypedArrayBuffer { base: x } => *x == v,
            MemLoc::Global { .. } | MemLoc::BumpState | MemLoc::Top => true,
        })
    };
    match fact {
        Fact::NoAlias(a, b) => covers(*a) || covers(*b),
        Fact::NonNull(v)
        | Fact::ValueType(v, _)
        | Fact::ExactInteger(v)
        | Fact::IntRange(v, ..)
        | Fact::ShapeFact(v, _)
        | Fact::OwnDataProperty(v, _)
        | Fact::PrototypeFact(v, _)
        | Fact::InBounds(v, ..)
        | Fact::StableBacking(v)
        | Fact::NoEscape(v)
        | Fact::NoCapture(v)
        | Fact::IdentityPreserved(v)
        | Fact::CallTarget(v, _)
        | Fact::Aligned(v, _) => covers(*v),
        Fact::MemoryDependenceFree(_) | Fact::FPReassoc(_) => false,
    }
}

/// Measure the refusal categories of one function under the coarse
/// location relation and under the footprint relation.
///
/// The "before" is the relation the shipped code uses today
/// ([`def_affects`] plus the mirrored cover rule); the "after" is the
/// DORADD Phase-1 relation. A pair the footprint relation *sharpens*
/// (coarse kills, footprint does not) is only ever a pair the footprint
/// relation proved disjoint — the soundness argument is in
/// [`footprint_def_affects`], and the independent verifier re-derives the
/// table before any consumer may lean on it.
pub fn measure_footprint_refusals(
    func: &PcssaFunction,
    effects: &HashMap<InstId, EffectSummary>,
    facts: &FactSet,
    footprints: &FootprintTable,
    established: &[Fact],
) -> FootprintRefusalStats {
    let events = derive_memory_events(func, effects, facts);
    let mut stats = FootprintRefusalStats::default();

    let defs: Vec<InstId> = events
        .iter()
        .filter(|(_, ev)| ev.top_clobber || !ev.writes.is_empty())
        .map(|(i, _)| *i)
        .collect();
    let uses: Vec<InstId> = events
        .iter()
        .filter(|(_, ev)| ev.top_read || !ev.reads.is_empty())
        .map(|(i, _)| *i)
        .collect();

    for def_inst in &defs {
        let def_ev = &events[def_inst];
        for use_inst in &uses {
            if def_inst == use_inst {
                continue;
            }
            let use_ev = &events[use_inst];
            stats.pairs += 1;
            // The coarse relation: any write location affects any read
            // location (fact-gated, exactly as the overlay's transfer
            // function decides a kill).
            let coarse = def_ev.top_clobber
                || use_ev.top_read
                || def_ev.writes.iter().any(|w| {
                    use_ev.reads
                        .iter()
                        .any(|r| def_affects(facts, w, r))
                });
            // The fact-blind structural relation: the refusal-level
            // baseline a consumer without the witnesses sees.
            let structural = def_ev.top_clobber
                || use_ev.top_read
                || def_ev
                    .writes
                    .iter()
                    .any(|w| use_ev.reads.iter().any(|r| w.may_alias(r)));
            let fp = footprint_def_affects(facts, footprints, *def_inst, *use_inst);
            if coarse {
                stats.coarse_kills += 1;
            }
            if structural {
                stats.structural_kills += 1;
            }
            if fp {
                stats.footprint_kills += 1;
            }
            if fp && !coarse {
                // The footprint relation killed a pair the coarse relation
                // keeps: the derivation understated a region. Soundness
                // invariant — must stay zero.
                stats.unsound_pairs += 1;
            }
            if coarse && !fp {
                stats.sharpened_pairs += 1;
            }
            if structural && !fp {
                // A refusal the footprint relation discharges: different
                // SSA bases with no witness visible to the structural
                // relation, proved disjoint by the verified footprints.
                let def_bases: BTreeSet<ValueId> =
                    def_ev.writes.iter().filter_map(|l| l.base()).collect();
                let use_bases: BTreeSet<ValueId> =
                    use_ev.reads.iter().filter_map(|l| l.base()).collect();
                if def_bases.is_disjoint(&use_bases) {
                    stats.unproven_cross_base_sharpened += 1;
                }
            }
        }
    }

    for def_inst in &defs {
        let def_ev = &events[def_inst];
        for f in established {
            let coarse = coarse_location_cover_kills_fact(def_ev, f);
            let fp = footprint_kills_fact(facts, footprints, *def_inst, f);
            if coarse {
                stats.coarse_fact_kills += 1;
            }
            if fp {
                stats.footprint_fact_kills += 1;
            }
            if coarse && !fp {
                stats.fact_kills_removed += 1;
            }
        }
    }

    for (_, fp) in footprints.iter() {
        if fp.is_unknown() {
            stats.unknown_footprints += 1;
        } else {
            stats.known_footprints += 1;
        }
    }

    stats
}