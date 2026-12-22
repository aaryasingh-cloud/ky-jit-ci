// JX-IR Tier-2 — the feedback reader (read-only over the existing vectors)
//
// Tier-2's evidence comes from structures it does not own and never writes:
//
//   * `ic::feedback::FeedbackVector` — one slot per site, with a dominant
//     observation and a saturating hit count (INVARIANT 5: non-semantic,
//     never a certificate).
//   * `ic::vm_ic::IcSiteTable` / `IcSite` — the bounded site state machine
//     (uninitialized → monomorphic → polymorphic → megamorphic) with hits,
//     misses, guard shapes and the cached handler.
//   * `vm::interpreter::FeedbackSnapshot` — the VM's live per-function entry
//     and backedge counters, the only dynamic hotness signal that exists today.
//
// All three are normalized here into one `FunctionFeedback` the classifier can
// read without knowing where the evidence came from. Nothing in this module
// mutates, allocates unboundedly, or trusts a counter: a missing vector is
// `Unknown`, not a default answer.

use crate::ic::feedback::{FeedbackSlot, FeedbackVector, TypeFeedback};
use crate::ic::vm_ic::{IcSite, IcSiteTable, SiteId};
use crate::ssa::ShapeId;
use crate::ssa::braun::FId;
use crate::vm::interpreter::FeedbackSnapshot;

/// Upper bound on how many slots/sites one read will inspect. The vectors are
/// already bounded by their own capacity; this keeps a hostile or corrupt
/// table from making classification expensive.
pub const MAX_READ_SLOTS: usize = 4096;

/// What kind of bytecode site a feedback slot describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SiteKind {
    /// A get/set property site (shape-guardable).
    Property,
    /// A call site (callee-pinnable).
    Call,
    /// Anything else.
    Other,
}

/// A site's IC state, normalized from `IcStateKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SiteState {
    Uninitialized,
    Monomorphic,
    Polymorphic,
    Megamorphic,
    /// No IC evidence supplied for this site.
    Unknown,
}

/// The normalized view of one site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SiteFeedback {
    pub site: u32,
    pub kind: SiteKind,
    pub state: SiteState,
    pub hits: u64,
    pub misses: u64,
    /// The shapes the site's guard compares against (monomorphic: exactly one).
    pub shapes: Vec<ShapeId>,
    /// Bounded log length: how many state transitions the site has taken.
    pub transitions: usize,
    /// The callee a monomorphic call site cached, when the IC resolved one.
    pub call_target: Option<FId>,
}

impl SiteFeedback {
    /// The single cached shape, when the site is monomorphic on one.
    pub fn mono_shape(&self) -> Option<ShapeId> {
        (self.state == SiteState::Monomorphic)
            .then(|| self.shapes.first().copied())
            .flatten()
    }

    /// A shape pin needs one shape, a monomorphic site and enough hits that
    /// the observation is not a fluke.
    pub fn shape_pin_ok(&self, min_hits: u64) -> bool {
        let total = self.hits + self.misses;
        total >= min_hits && self.state == SiteState::Monomorphic && self.shapes.len() == 1
    }

    /// A call pin needs the IC to have resolved a direct target at a
    /// monomorphic site (the shape guard still runs; this is only the
    /// payload).
    pub fn call_pin(&self) -> Option<FId> {
        (self.state == SiteState::Monomorphic)
            .then(|| self.call_target)
            .flatten()
    }
}

/// One normalized feedback-vector slot (the `ic::feedback` side).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotFeedback {
    pub slot: u32,
    pub dominant: SlotObservation,
    pub hits: u64,
}

/// What a slot recorded, without the raw kind discriminant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlotObservation {
    Empty,
    Type(TypeFeedback),
    Shape(ShapeId),
    CallTarget(FId),
    BinaryOp(TypeFeedback, TypeFeedback),
}

/// Everything the classifier needs to know about one function.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FunctionFeedback {
    pub fid: u32,
    /// Entries into the body (saturating; 0 = never executed).
    pub entries: u32,
    /// Total executed backedges across all loop headers.
    pub backedges_total: u32,
    /// The hottest single loop header.
    pub max_backedge: u32,
    /// Loop headers (block ids), ascending.
    pub loop_headers: Vec<u32>,
    /// Normalized per-site evidence, ordered by site index.
    pub sites: Vec<SiteFeedback>,
}

impl FunctionFeedback {
    pub fn executed(&self) -> bool {
        self.entries > 0
    }

    pub fn mono_sites(&self) -> usize {
        self.sites
            .iter()
            .filter(|s| s.state == SiteState::Monomorphic)
            .count()
    }

    pub fn poly_sites(&self) -> usize {
        self.sites
            .iter()
            .filter(|s| s.state == SiteState::Polymorphic)
            .count()
    }

    pub fn mega_sites(&self) -> usize {
        self.sites
            .iter()
            .filter(|s| s.state == SiteState::Megamorphic)
            .count()
    }

    /// Sites whose IC resolved a direct callee.
    pub fn resolved_calls(&self) -> usize {
        self.sites.iter().filter(|s| s.call_target.is_some()).count()
    }
}

/// Read the live VM feedback sidecar for one function.
///
/// `None` (or a zeroed snapshot) means "never executed": the classifier reads
/// that as cold, which is the safe answer.
pub fn from_vm_snapshot(fid: u32, snap: Option<&FeedbackSnapshot>) -> FunctionFeedback {
    let mut out = FunctionFeedback {
        fid,
        ..FunctionFeedback::default()
    };
    if let Some(s) = snap {
        out.entries = s.entries as u32;
        out.loop_headers = s.loop_headers.clone();
        out.backedges_total = s
            .backedges
            .iter()
            .map(|b| *b as u32)
            .fold(0u32, |acc, b| acc.saturating_add(b));
        out.max_backedge = s.backedges.iter().map(|b| *b as u32).max().unwrap_or(0);
    }
    out
}

/// Read an existing `ic::vm_ic` site table into normalized site evidence.
///
/// `kinds` labels each site index (property vs call vs other); a missing label
/// reads as `Other`. Bounded by `MAX_READ_SLOTS` and by the table's own length.
pub fn read_site_table(table: &IcSiteTable, kinds: &[SiteKind]) -> Vec<SiteFeedback> {
    let len = table.len().min(MAX_READ_SLOTS);
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let site: Option<&IcSite> = table.get(SiteId(i as u32));
        let Some(site) = site else { continue };
        out.push(read_ic_site(i as u32, site, kinds.get(i).copied().unwrap_or(SiteKind::Other)));
    }
    out
}

/// Normalize one `IcSite`.
pub fn read_ic_site(site: u32, ic: &IcSite, kind: SiteKind) -> SiteFeedback {
    let state = match ic.state_kind() {
        crate::ic::vm_ic::IcStateKind::Uninitialized => SiteState::Uninitialized,
        crate::ic::vm_ic::IcStateKind::Monomorphic => SiteState::Monomorphic,
        crate::ic::vm_ic::IcStateKind::Polymorphic => SiteState::Polymorphic,
        crate::ic::vm_ic::IcStateKind::Megamorphic => SiteState::Megamorphic,
    };
    let shapes = ic.guard_shapes();
    let call_target = match ic.state() {
        crate::ic::vm_ic::IcState::Monomorphic { handler, .. } => match handler {
            crate::ic::vm_ic::IcHandlerKind::CallTarget { target, .. } => Some(*target),
            _ => None,
        },
        _ => None,
    };
    SiteFeedback {
        site,
        kind,
        state,
        hits: ic.hits(),
        misses: ic.misses(),
        shapes,
        transitions: ic.transition_count(),
        call_target,
    }
}

/// Read an existing `ic::feedback::FeedbackVector` into normalized slots.
///
/// Bounded by the vector's own capacity (and `MAX_READ_SLOTS`): the reclaim
/// policy's eviction count is carried in the summary rather than per slot.
pub fn read_feedback_vector(fv: &FeedbackVector) -> (Vec<SlotFeedback>, VectorSummary) {
    let len = fv.capacity().min(MAX_READ_SLOTS);
    let mut out = Vec::with_capacity(len);
    for (slot, entry) in fv.slots.iter().take(len).enumerate() {
        let (dominant, hits) = match entry {
            FeedbackSlot::Empty => (SlotObservation::Empty, 0),
            FeedbackSlot::TypeFeedback { observed_type, count } => {
                (SlotObservation::Type(*observed_type), *count as u64)
            }
            FeedbackSlot::ShapeFeedback { shape_id, count } => {
                (SlotObservation::Shape(*shape_id), *count as u64)
            }
            FeedbackSlot::CallTargetFeedback { func_id, count } => {
                (SlotObservation::CallTarget(*func_id), *count as u64)
            }
            FeedbackSlot::BinaryOpFeedback { lhs_type, rhs_type, count } => (
                SlotObservation::BinaryOp(*lhs_type, *rhs_type),
                *count as u64,
            ),
        };
        out.push(SlotFeedback {
            slot: slot as u32,
            dominant,
            hits,
        });
    }
    (out, VectorSummary::of(fv))
}

/// The vector-level scalars a classifier may read.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VectorSummary {
    pub capacity: usize,
    pub occupied: usize,
    pub total_hits: u64,
    pub reclaim_count: u32,
    /// INVARIANT 5, re-checked here rather than assumed: a vector that claims
    /// to be semantic is rejected by the reader, not silently trusted.
    pub claims_semantic: bool,
}

impl VectorSummary {
    pub fn of(fv: &FeedbackVector) -> Self {
        Self {
            capacity: fv.capacity(),
            occupied: fv.len(),
            total_hits: fv.total_hits(),
            reclaim_count: fv.reclaim_count(),
            claims_semantic: fv.is_semantic(),
        }
    }

    /// A vector is usable evidence only while it stays non-semantic and
    /// inside its bound.
    pub fn is_trustworthy(&self) -> bool {
        !self.claims_semantic && self.occupied <= self.capacity
    }
}