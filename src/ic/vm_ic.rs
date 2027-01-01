// JX-IR VM-Side Inline Cache — Phase 2 IC/PIC foundation (AGENTS.md §2.2)
//
// Bounded monomorphic → polymorphic → megamorphic inline caches for the JX-VM
// bytecode path, shape-guarded with `crate::ir::shapes::ShapeId` (the shape
// half of the real object-header guard word, `ir::types::GuardWord`).
//
// This is the NEW VM-side IC (`ic/vm_ic.rs`); `ic/full_ic.rs` stays intact
// until the Phase 3 migration gate (migration-matrix row 21). Patterns
// (state machine, guard-word keying, miss handlers) are reused from
// `full_ic.rs`, but every cache here is BOUNDED: polymorphic entries are
// capped at `POLY_MAX_ENTRIES` and the megamorphic state keeps no per-shape
// entries at all — its fallback is the generic semantic helper call.
//
// The site table is bounded too: `IcSiteTable` caps its site Vec at
// `DEFAULT_SITE_CAPACITY` (configurable via `new_with_capacity`) and aliases
// every larger `SiteId` to one shared megamorphic overflow site, so a bogus
// or corrupt id (e.g. `SiteId(u32::MAX)` from a buggy lowering) can never
// trigger the multi-GB allocation an unbounded Vec would request.
//
// INVARIANT 5 (non-negotiable): an IC entry is NOT a certificate. The shape
// guard in the bytecode/native path is never erased because a site is
// "warm" — `IcSite::requires_guard` is always true, and `lookup` always
// compares the shape. Feedback vectors (`ic/feedback.rs`) record hits for
// policy only; they never remove a guard.
//
// Deterministic, no panics, no I/O: counters and a bounded transition log
// are the only observable state.

use crate::ir::pcssa::ops::{GuardRecipe, TerminalAction};
use crate::ir::guards::GuardEpoch;
use crate::ssa::ShapeId;
use crate::ssa::braun::FId;
use crate::ic::feedback::FeedbackVector;
use crate::ic::guard_recipes::{
    HelperId, PropertyGuardKind, PropertyGuardRecipe, GuardTerminal, REQUIRED_DIRECT_GUARDS,
    GuardAdmission, GuardBook, GuardEntry,
};

/// Maximum number of distinct shapes a polymorphic site caches before it
/// goes megamorphic. Monomorphic is the bound-1 case of the same ladder.
pub const POLY_MAX_ENTRIES: usize = 4;

/// Bound on the transition log (debug/PGO only; oldest entry is dropped).
const MAX_TRANSITION_LOG: usize = 64;

/// Default bound on the number of IC sites one `IcSiteTable` (one function's
/// feedback vector) will allocate. A `SiteId` at or beyond this bound does
/// not grow the table — it aliases the shared megamorphic overflow site.
///
/// 1<<20 sites is far beyond any real function's bytecode-site count, and it
/// bounds the worst-case table allocation to roughly
/// `DEFAULT_SITE_CAPACITY * size_of::<IcSite>()` (tens of MB, grown lazily)
/// instead of the ~300 GB an unbounded Vec would request for
/// `SiteId(u32::MAX)`.
pub const DEFAULT_SITE_CAPACITY: usize = 1 << 20;

/// Identifies one IC site: a slot in a per-function feedback vector, keyed
/// by the bytecode PC the site lives at. Owned by the VM lowering, but the
/// id itself is a plain index so this module stays decoupled from
/// `src/vm/*` (owned by a parallel agent).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SiteId(pub u32);

/// Coarse state of a site, for feedback slots and the transition log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IcStateKind {
    Uninitialized,
    Monomorphic,
    Polymorphic,
    Megamorphic,
}

/// What a miss at this site resolved to for one shape: the cached handler kind.
///
/// The handler is the *fast-path payload* the guarded code uses after the
/// shape compare succeeds — a direct field offset for property access, a
/// direct call target for a call site. It is only ever reached through the
/// shape guard; it is not a certificate of anything.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IcHandlerKind {
    /// `get_prop` resolved to a direct slot load at this byte offset.
    LoadOffset { offset: usize, recipe: GuardRecipe },
    /// `set_prop` resolved to a direct slot store at this byte offset.
    StoreOffset { offset: usize, recipe: GuardRecipe },
    /// `call` resolved to this direct callee.
    CallTarget { target: FId, recipe: GuardRecipe },
    /// Anything else: the site stays on the generic semantic helper.
    Generic,
}

/// The bounded state machine of one IC site (AGENTS.md §2.2).
///
/// - `Monomorphic` caches exactly one (shape, handler).
/// - `Polymorphic` caches a bounded `Vec<(shape, handler)>` — recording a
///   distinct shape beyond `POLY_MAX_ENTRIES` transitions to `Megamorphic`.
/// - `Megamorphic` caches nothing: every lookup misses and the caller runs
///   the generic helper (the megamorphic fallback).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IcState {
    Uninitialized,
    Monomorphic { shape: ShapeId, handler: IcHandlerKind, recipe: GuardRecipe },
    Polymorphic { entries: Vec<(ShapeId, IcHandlerKind, GuardRecipe)> },
    Megamorphic,
}

impl IcState {
    pub fn kind(&self) -> IcStateKind {
        match self {
            IcState::Uninitialized => IcStateKind::Uninitialized,
            IcState::Monomorphic { .. } => IcStateKind::Monomorphic,
            IcState::Polymorphic { .. } => IcStateKind::Polymorphic,
            IcState::Megamorphic => IcStateKind::Megamorphic,
        }
    }

    /// The shapes the fast path still compares, in cache order. Empty when
    /// uninitialized AND when megamorphic — the two are NOT the same state
    /// (uninitialized will cache on the next `record`; megamorphic is
    /// terminal and never caches again), so an empty result must be
    /// disambiguated with `is_megamorphic()` / `kind()`. Never emptied by
    /// hits, feedback, or reclaims — that is invariant 5 made inspectable.
    pub fn guard_shapes(&self) -> Vec<ShapeId> {
        match self {
            IcState::Uninitialized => Vec::new(),
            IcState::Monomorphic { shape, .. } => vec![*shape],
            IcState::Polymorphic { entries } => entries.iter().map(|(s, _, _)| *s).collect(),
            // Megamorphic keeps no per-shape entries, but the site still
            // guards: the generic fallback is reached only after the guard
            // word fails every cached expectation, so the guard is emitted
            // unconditionally (see `IcSite::requires_guard`).
            IcState::Megamorphic => Vec::new(),
        }
    }

    /// True iff this state is `Megamorphic`. Disambiguates the empty
    /// `guard_shapes()` of `Megamorphic` from the empty `guard_shapes()` of
    /// `Uninitialized`: the former is terminal (every lookup misses to the
    /// generic helper, `record` keeps it megamorphic), the latter has simply
    /// not learned anything yet.
    pub fn is_megamorphic(&self) -> bool {
        matches!(self, IcState::Megamorphic)
    }
}

/// One bounded inline-cache site on the VM path.
#[derive(Debug, Clone)]
pub struct IcSite {
    state: IcState,
    hits: u64,
    misses: u64,
    /// Bounded log of (from, to) state transitions, for PGO/debug only.
    transition_log: Vec<(IcStateKind, IcStateKind)>,
}

impl IcSite {
    pub fn new() -> Self {
        Self {
            state: IcState::Uninitialized,
            hits: 0,
            misses: 0,
            transition_log: Vec::new(),
        }
    }

    /// A site pinned to the megamorphic state: it caches no (shape, handler)
    /// entry, every `lookup` misses, and `record` leaves it megamorphic.
    /// Used for `IcSiteTable`'s shared overflow site, which must never cache
    /// a handler — handlers are site-specific (one site's field offset is
    /// another site's wrong answer), so a shared cache entry would be
    /// unsound. The megamorphic fallback (generic semantic helper) is always
    /// correct.
    pub fn megamorphic() -> Self {
        Self {
            state: IcState::Megamorphic,
            hits: 0,
            misses: 0,
            transition_log: Vec::new(),
        }
    }

    /// True iff this site is megamorphic (see `IcState::is_megamorphic`).
    pub fn is_megamorphic(&self) -> bool {
        self.state.is_megamorphic()
    }

    /// Pin this site to the megamorphic state if it is not already
    /// (idempotent; the transition log stays bounded).
    fn pin_megamorphic(&mut self) {
        if self.state_kind() == IcStateKind::Megamorphic {
            return;
        }
        let old = self.state.kind();
        self.state = IcState::Megamorphic;
        if self.transition_log.len() >= MAX_TRANSITION_LOG {
            self.transition_log.remove(0);
        }
        self.transition_log.push((old, IcStateKind::Megamorphic));
    }

    pub fn state(&self) -> &IcState {
        &self.state
    }

    pub fn state_kind(&self) -> IcStateKind {
        self.state.kind()
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }

    pub fn transition_count(&self) -> usize {
        self.transition_log.len()
    }

    /// INVARIANT 5: the site always emits a shape guard on the fast path,
    /// whatever its state, however many hits the feedback vector recorded.
    /// An IC entry caches a handler; it never replaces the guard.
    pub fn requires_guard(&self) -> bool {
        true
    }

    /// The shapes the emitted guard compares against (empty when
    /// uninitialized — the site has not learned anything yet, so the guard
    /// is the generic shape check, not a cached compare).
    pub fn guard_shapes(&self) -> Vec<ShapeId> {
        self.state.guard_shapes()
    }

    /// Fast path: look the site up by the receiver's shape. `Some(handler)`
    /// is a hit — the caller still runs the shape guard first, the handler
    /// is only the payload. `None` is a miss: run the generic semantic
    /// helper and then `record`.
    pub fn lookup(&mut self, shape: ShapeId) -> Option<IcHandlerKind> {
        let hit = match &self.state {
            IcState::Uninitialized | IcState::Megamorphic => None,
            IcState::Monomorphic { shape: s, handler, .. } => {
                if *s == shape {
                    Some(handler.clone())
                } else {
                    None
                }
            }
            IcState::Polymorphic { entries } => {
                let mut found = None;
                for (s, h, _) in entries {
                    if *s == shape {
                        found = Some(h.clone());
                        break;
                    }
                }
                found
            }
        };
        if hit.is_some() {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
        hit
    }

    /// Miss path: record what the generic helper resolved for `shape`.
    /// Drives the mono → poly → mega ladder at the bounds.
    pub fn record(&mut self, shape: ShapeId, handler: IcHandlerKind) {
        let old = self.state.kind();
        // Extract recipe from handler for storage in state
        let recipe = match &handler {
            IcHandlerKind::LoadOffset { recipe, .. }
            | IcHandlerKind::StoreOffset { recipe, .. }
            | IcHandlerKind::CallTarget { recipe, .. } => recipe.clone(),
            IcHandlerKind::Generic => {
                // Generic handler has no recipe; create a minimal one
                GuardRecipe {
                    guards: vec![],
                    terminal: TerminalAction::LoadOffset { base: crate::ir::pcssa::ids::ValueId(0), offset: 0 },
                    deopt_continuation: 0,
                }
            }
        };
        self.state = match std::mem::replace(&mut self.state, IcState::Uninitialized) {
            IcState::Uninitialized => IcState::Monomorphic { shape, handler, recipe: recipe.clone() },
            IcState::Monomorphic { shape: s, handler: h, recipe: _ } => {
                if s == shape {
                    // Same shape re-learned (e.g. after invalidation of a
                    // prototype dependency): refresh the handler, stay mono.
                    IcState::Monomorphic { shape, handler, recipe }
                } else {
                    IcState::Polymorphic {
                        entries: vec![(s, h, recipe.clone()), (shape, handler, recipe)],
                    }
                }
            }
            IcState::Polymorphic { mut entries } => {
                let mut replaced = false;
                for e in entries.iter_mut() {
                    if e.0 == shape {
                        e.1 = handler.clone();
                        e.2 = recipe.clone();
                        replaced = true;
                        break;
                    }
                }
                if replaced {
                    IcState::Polymorphic { entries }
                } else if entries.len() < POLY_MAX_ENTRIES {
                    entries.push((shape, handler, recipe));
                    IcState::Polymorphic { entries }
                } else {
                    // Bound exceeded: megamorphic. No per-shape entries are
                    // kept — the fallback is the generic helper call.
                    IcState::Megamorphic
                }
            }
            IcState::Megamorphic => IcState::Megamorphic,
        };
        let new = self.state.kind();
        if new != old {
            if self.transition_log.len() >= MAX_TRANSITION_LOG {
                self.transition_log.remove(0);
            }
            self.transition_log.push((old, new));
        }
    }

    /// Drop every cached entry for `shape` (prototype/shape invalidation) and
    /// degrade the state machine accordingly. The guard itself is untouched
    /// (invariant 5): the site still compares shapes on every access.
    pub fn invalidate_shape(&mut self, shape: ShapeId) {
        let old = self.state.kind();
        self.state = match std::mem::replace(&mut self.state, IcState::Uninitialized) {
            IcState::Monomorphic { shape: s, handler, recipe } => {
                if s == shape {
                    IcState::Uninitialized
                } else {
                    // The surviving entry keeps its handler: invalidation
                    // drops entries, it never rewrites what a live entry
                    // resolved to.
                    IcState::Monomorphic { shape: s, handler, recipe }
                }
            }
            IcState::Polymorphic { entries } => {
                let kept: Vec<(ShapeId, IcHandlerKind, GuardRecipe)> =
                    entries.into_iter().filter(|(s, _, _)| *s != shape).collect();
                match kept.len() {
                    0 => IcState::Uninitialized,
                    1 => match kept.first() {
                        Some((s, h, r)) => IcState::Monomorphic {
                            shape: *s,
                            handler: h.clone(),
                            recipe: r.clone(),
                        },
                        None => IcState::Uninitialized,
                    },
                    _ => IcState::Polymorphic { entries: kept },
                }
            }
            other => other,
        };
        let new = self.state.kind();
        if new != old {
            if self.transition_log.len() >= MAX_TRANSITION_LOG {
                self.transition_log.remove(0);
            }
            self.transition_log.push((old, new));
        }
    }

    /// Global invalidation (e.g. a world change): back to uninitialized.
    pub fn invalidate_all(&mut self) {
        let old = self.state.kind();
        self.state = IcState::Uninitialized;
        if old != IcStateKind::Uninitialized {
            if self.transition_log.len() >= MAX_TRANSITION_LOG {
                self.transition_log.remove(0);
            }
            self.transition_log.push((old, IcStateKind::Uninitialized));
        }
    }
}

impl Default for IcSite {
    fn default() -> Self {
        Self::new()
    }
}

/// A per-function collection of IC sites, addressed by `SiteId` — the VM
/// side of the feedback vector's IC slots. Bounded by construction: sites
/// are created once per bytecode site and the Vec never grows past
/// `capacity`. Any `SiteId` at or beyond `capacity` aliases the single
/// shared megamorphic `overflow` site instead of allocating, so a bogus or
/// corrupt id (e.g. `SiteId(u32::MAX)` from a buggy lowering) cannot cause
/// an unbounded (multi-GB) allocation.
#[derive(Debug, Clone)]
pub struct IcSiteTable {
    sites: Vec<IcSite>,
    capacity: usize,
    /// Shared fallback for every `SiteId >= capacity`. Pinned megamorphic:
    /// it never caches a handler, so every lookup through it misses to the
    /// generic semantic helper (the always-correct fallback).
    overflow: IcSite,
}

impl IcSiteTable {
    pub fn new() -> Self {
        Self::new_with_capacity(DEFAULT_SITE_CAPACITY)
    }

    /// A table whose site Vec is capped at `capacity` entries
    /// (0 = every id goes to the overflow site).
    pub fn new_with_capacity(capacity: usize) -> Self {
        Self {
            sites: Vec::new(),
            capacity,
            overflow: IcSite::megamorphic(),
        }
    }

    /// The maximum number of real sites this table will ever allocate.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The shared overflow site that every `SiteId >= capacity` aliases.
    pub fn overflow_site(&self) -> &IcSite {
        &self.overflow
    }

    /// The site for `site`, creating it (uninitialized) on first use.
    ///
    /// Ids below `capacity` grow the table as before, but never past
    /// `capacity`. Ids at or beyond `capacity` return the shared
    /// megamorphic overflow site — no allocation happens for them.
    pub fn site(&mut self, site: SiteId) -> &mut IcSite {
        let idx = site.0 as usize;
        if idx < self.capacity {
            while self.sites.len() <= idx {
                self.sites.push(IcSite::new());
            }
            &mut self.sites[idx]
        } else {
            self.overflow.pin_megamorphic();
            &mut self.overflow
        }
    }

    /// The already-created site for `site`, if any. Overflow ids return
    /// `None` here (they are not stored in the Vec) — use `overflow_site()`
    /// to inspect the shared fallback.
    pub fn get(&self, site: SiteId) -> Option<&IcSite> {
        self.sites.get(site.0 as usize)
    }

    /// Number of real (non-overflow) sites created so far; never exceeds
    /// `capacity()`.
    pub fn len(&self) -> usize {
        self.sites.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    /// Invalidate every site that cached `shape`.
    pub fn invalidate_shape(&mut self, shape: ShapeId) {
        for site in &mut self.sites {
            site.invalidate_shape(shape);
        }
        self.overflow.pin_megamorphic();
    }

    pub fn invalidate_all(&mut self) {
        for site in &mut self.sites {
            site.invalidate_all();
        }
        // The overflow site is pinned megamorphic again: it must never
        // start caching handlers after a global invalidation.
        self.overflow.pin_megamorphic();
    }
}

impl Default for IcSiteTable {
    fn default() -> Self {
        Self::new()
    }
}

/// JXValue — tagged JavaScript value representation at the VM boundary.
/// This is the boundary representation used by the VM interpreter and IC handlers.
/// NaN-boxing evaluation is deferred; this is a simple tagged union for now.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum JXValue {
    Undefined,
    Null,
    Boolean(bool),
    Int32(i32),
    Float64(f64),
    String(u32),      // String table index
    Object(u32),      // Heap object index
    BigInt(u64),      // Simplified BigInt
}

/// IcHandler struct with guard recipe, shape ID, and handler function.
/// This is the fast-path payload executed after the shape guard succeeds.
#[derive(Debug, Clone)]
pub struct IcHandler {
    pub recipe: GuardRecipe,
    pub shape_id: Option<ShapeId>,
    pub handler_fn: fn(&mut dyn IcContext) -> JXValue,
}

/// Context trait for IC handler execution.
/// Provides access to VM state needed by handler functions.
pub trait IcContext {
    fn get_receiver(&self) -> JXValue;
    fn get_property(&self, offset: usize) -> JXValue;
    fn set_property(&mut self, offset: usize, value: JXValue);
    fn call_function(&mut self, func_id: FId, args: &[JXValue]) -> JXValue;
    fn get_feedback_vector(&mut self) -> Option<&mut FeedbackVector>;
    fn get_site_id(&self) -> SiteId;
}

/// Transition from monomorphic to polymorphic state.
/// Called when a second distinct shape is observed at a monomorphic site.
pub fn transition_monomorphic_to_polymorphic(
    site: &mut IcSite,
    new_shape: ShapeId,
    new_handler: IcHandler,
) {
    let old_state = std::mem::replace(&mut site.state, IcState::Uninitialized);
    let old_kind = old_state.kind();
    let recipe = new_handler.recipe.clone();
    let handler_kind = ic_handler_to_kind(new_handler);
    site.state = match old_state {
        IcState::Monomorphic { shape, handler, recipe: old_recipe } => {
            if shape == new_shape {
                // Same shape: refresh handler, stay monomorphic
                IcState::Monomorphic { shape, handler: handler_kind, recipe }
            } else {
                // Different shape: transition to polymorphic with both entries
                IcState::Polymorphic {
                    entries: vec![
                        (shape, handler, old_recipe),
                        (new_shape, handler_kind, recipe),
                    ],
                }
            }
        }
        other => other, // Should not happen, but handle gracefully
    };
    let new_kind = site.state.kind();
    if new_kind != old_kind {
        if site.transition_log.len() >= MAX_TRANSITION_LOG {
            site.transition_log.remove(0);
        }
        site.transition_log.push((old_kind, new_kind));
    }
}

/// Convert IcHandler struct to IcHandlerKind enum for storage in IcState.
fn ic_handler_to_kind(handler: IcHandler) -> IcHandlerKind {
    // For now, create a LoadOffset kind with the recipe
    // In real implementation, this would depend on the handler type
    IcHandlerKind::LoadOffset {
        offset: 0,
        recipe: handler.recipe,
    }
}

/// Transition from polymorphic to megamorphic state.
/// Called when the polymorphic entry bound is exceeded.
pub fn transition_polymorphic_to_megamorphic(site: &mut IcSite) {
    let old_kind = site.state.kind();
    if old_kind != IcStateKind::Polymorphic {
        return; // Already megamorphic or not polymorphic
    }
    site.state = IcState::Megamorphic;
    if site.transition_log.len() >= MAX_TRANSITION_LOG {
        site.transition_log.remove(0);
    }
    site.transition_log.push((old_kind, IcStateKind::Megamorphic));
}

/// Execute the IC at a site for a given shape.
/// Dispatches based on state, executes guard recipe, on miss calls ic_miss_handler.
pub fn execute_ic(
    site: &mut IcSite,
    shape: ShapeId,
    ctx: &mut dyn IcContext,
) -> JXValue {
    // Fast path: try lookup
    if let Some(handler_kind) = site.lookup(shape) {
        // Guard check would happen here in real implementation
        // For now, execute a generic handler based on the handler kind
        execute_handler_kind(handler_kind, ctx)
    } else {
        // Miss: call miss handler
        ic_miss_handler(site, shape, ctx)
    }
}

/// IC miss handler — calls generic helper, records feedback, attempts to specialize.
pub fn ic_miss_handler(
    site: &mut IcSite,
    shape: ShapeId,
    ctx: &mut dyn IcContext,
) -> JXValue {
    // Get site ID before mutable borrow
    let site_id = ctx.get_site_id();
    
    // Call the generic semantic helper (placeholder)
    let result = generic_helper(shape, ctx);
    
    // Record feedback
    if let Some(fv) = ctx.get_feedback_vector() {
        fv.record_shape(site_id.0 as usize, shape);
    }
    
    // Attempt to specialize based on current state
    let handler = IcHandler {
        recipe: GuardRecipe {
            guards: vec![],
            terminal: TerminalAction::LoadOffset { 
                base: crate::ir::pcssa::ids::ValueId(0), 
                offset: 0 
            },
            deopt_continuation: 0,
        },
        shape_id: Some(shape),
        handler_fn: generic_handler_fn,
    };
    
    site.record(shape, ic_handler_to_kind(handler));
    
    result
}

/// Generic semantic helper fallback.
fn generic_helper(_shape: ShapeId, ctx: &mut dyn IcContext) -> JXValue {
    // In real implementation, this would call the VM's generic property access
    // For now, return a placeholder
    ctx.get_receiver()
}

/// Generic handler function for IC entries.
fn generic_handler_fn(ctx: &mut dyn IcContext) -> JXValue {
    generic_helper(ShapeId(0), ctx)
}

/// Execute a handler kind (from IcState) with the context.
fn execute_handler_kind(handler: IcHandlerKind, ctx: &mut dyn IcContext) -> JXValue {
    match handler {
        IcHandlerKind::LoadOffset { offset, .. } => ctx.get_property(offset),
        IcHandlerKind::StoreOffset { offset, .. } => {
            // For store, we'd need a value - placeholder
            ctx.set_property(offset, JXValue::Undefined);
            JXValue::Undefined
        }
        IcHandlerKind::CallTarget { target, .. } => ctx.call_function(target, &[]),
        IcHandlerKind::Generic => ctx.get_receiver(),
    }
}

// ---------------------------------------------------------------------------
// Per-bytecode-site own-DATA inline cache (JX-VM fast lane)
// ---------------------------------------------------------------------------

/// Number of set-associative ways one per-bytecode-site slot keeps.
///
/// Equal to `POLY_MAX_ENTRIES` — the same bound the site state machine above
/// uses — so a site that has learned `IC_WAYS` distinct `(heap owner, shape)`
/// pairs goes megamorphic and runs the generic semantic helper. The cache is
/// bounded by construction; it never grows with the number of shapes a site
/// happens to see.
pub const IC_WAYS: usize = POLY_MAX_ENTRIES;

/// One learned fact: "in heap `heap_owner`, an ordinary object of immutable
/// shape `shape_id` has an own DATA field named by this key at slot `slot`".
///
/// This is a *cache entry*, never a certificate (INVARIANT 5). The VM
/// re-compares every field of it on each access before the direct-offset
/// terminal runs, and re-checks the per-object predicates a shape cannot
/// prove (Proxy instance, ArrayBuffer sidecar, mapped arguments, array named
/// properties, non-writable descriptor attrs) on every access too.
///
/// 24 bytes, no `Option` discriminant: `shape_id == 0` marks a free way. Shape
/// ids are handed out from 1 (`Heap::next_shape_id`), and `get_shape(0)`
/// answers `None`, so no live object can ever carry shape id 0 — a free way
/// can never be mistaken for a learned fact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OwnDataSiteEntry {
    /// `Heap::owner_id()` of the heap the shape id was resolved in. Shape ids
    /// are per-heap, so this keeps two heaps' ids from aliasing.
    pub heap_owner: u64,
    /// The immutable, interned runtime shape id of the receiver.
    pub shape_id: u32,
    /// Index into `HeapObject::fields` (== index into `Shape::field_names`).
    pub slot: u32,
    /// Byte length of the key this entry was learned for.
    pub key_len: u32,
    /// Exact little-endian bytes for keys up to 4 bytes; FNV-1a otherwise.
    /// Key length disambiguates NUL padding; a short key never hashes on hit.
    /// This preserves the 24-byte entry and all existing guard fields.
    pub key_hash: u32,
}

impl OwnDataSiteEntry {
    /// A free way (never a learned fact).
    pub const EMPTY: OwnDataSiteEntry = OwnDataSiteEntry {
        heap_owner: 0,
        shape_id: 0,
        slot: 0,
        key_len: 0,
        key_hash: 0,
    };

    /// True when this way holds a learned fact.
    #[inline]
    pub fn is_used(&self) -> bool {
        self.shape_id != 0
    }

    /// Build an entry for `(heap_owner, shape_id, slot, key)`.
    pub fn new(heap_owner: u64, shape_id: u32, slot: usize, key: &str) -> Self {
        let bytes = key.as_bytes();
        OwnDataSiteEntry {
            heap_owner,
            shape_id,
            slot: slot as u32,
            key_len: bytes.len() as u32,
            key_hash: site_key_fingerprint(bytes),
        }
    }

    /// True when this entry describes `key` in `heap_owner`.
    ///
    /// Cheap-first: heap owner, then length, then the 32-bit hash. The key at a
    /// given bytecode PC is fixed for the function's lifetime (the sidecar is
    /// rebuilt when the module `Rc` changes identity), so this is defence in
    /// depth rather than the primary guarantee.
    ///
    /// A key of up to four bytes is compared as the exact bytes packed into
    /// [`Self::key_hash`] — the very value [`site_key_fingerprint`] stores for
    /// it — so the short-key hit path never calls the outlined fingerprint
    /// function and never hashes anything. Longer keys keep the FNV arm.
    #[inline]
    pub fn key_matches(&self, heap_owner: u64, key: &str) -> bool {
        let bytes = key.as_bytes();
        if self.heap_owner != heap_owner || bytes.len() as u32 != self.key_len {
            return false;
        }
        if bytes.len() <= 4 {
            return pack_short_key(bytes) == self.key_hash;
        }
        site_key_fingerprint(bytes) == self.key_hash
    }
}

/// A four-byte key needs no hash: its actual bytes fit into the existing
/// fingerprint field. The stored `key_len` distinguishes zero padding from
/// embedded NULs and the longer-key path remains the original FNV-1a.
/// ECMAScript strings are immutable; the cache's owner, shape, key and
/// per-object guards remain mandatory on every hit.
///
/// This is the single source of truth for the short-key fingerprint:
/// [`OwnDataSiteEntry::new`] stores it, [`OwnDataSiteEntry::key_matches`] and
/// [`InlineCacheSlot::lookup`] compare against it, and
/// [`site_key_fingerprint`] delegates its short-key arm here, so the three can
/// never disagree.
#[inline]
fn pack_short_key(bytes: &[u8]) -> u32 {
    let mut v = 0u32;
    let mut i = 0usize;
    while i < bytes.len() && i < 4 {
        v |= (bytes[i] as u32) << (8 * i);
        i += 1;
    }
    v
}

#[inline]
fn site_key_fingerprint(bytes: &[u8]) -> u32 {
    if bytes.len() <= 4 {
        pack_short_key(bytes)
    } else {
        fnv1a_32(bytes)
    }
}

/// FNV-1a over `bytes`, folded to 32 bits.
#[inline]
pub fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Number of consecutive fruitless probes (no hit, nothing learned) after
/// which a site stops probing for good.
///
/// A site that has never produced a hit and never accepted a fact is one the
/// own-DATA fast path cannot serve — its receiver is exotic, its shape is not
/// admitted, or the property simply is not an own data field. Probing it
/// forever is pure overhead, so the site goes terminal and the generic lane
/// (the correctness floor) runs unchanged, exactly as before this
/// optimisation existed.
pub const FRUITLESS_MISS_LIMIT: u8 = 4;

/// One per-bytecode-site inline cache for ordinary own DATA properties.
///
/// The state machine is the one `IcSite` above implements, reused verbatim
/// (`IcStateKind`, `POLY_MAX_ENTRIES`): uninitialized → monomorphic →
/// polymorphic → megamorphic, with megamorphic terminal and never caching
/// again. What differs is the KEY: this site is keyed on the runtime
/// `(heap owner, immutable shape id, exact key)` triple rather than on the
/// IR-side `ssa::ShapeId`, because the VM's authoritative shape identity is
/// the heap's `u32` shape id.
///
/// A miss is never a wrong answer: the caller runs the unchanged generic
/// semantic helper (`try_fast_ordinary_own_load_name` /
/// `vm_fast_ordinary_own_store_slot`), which is the correctness floor.
/// `#[repr(C)]` here is load-bearing, not stylistic. The default `repr(Rust)`
/// sorts fields by alignment, so the declaration order below was ignored: the
/// 96-byte `ways` array came first and the state bytes landed after it (offset
/// 112 in practice), i.e. every monomorphic hit touched the state's line *and*
/// the `ways[0]` line. With `repr(C)` the layout is exactly
///
/// | field            | offset    |
/// |------------------|-----------|
/// | `state`          | 0         |
/// | `disabled`       | 1         |
/// | `fruitless`      | 2         |
/// | `exact_long_key` | 8..24     |
/// | `ways`           | 24..120   |
///
/// so every byte a monomorphic hit reads — the state byte, the long-key
/// discriminant, and `ways[0]`'s owner/shape/len/hash — lives inside the
/// slot's first 48 bytes. A hit therefore touches at most two 64-byte lines
/// and only ONE whenever the slot base sits at line offset 0 or 16; before
/// this the hot prefix spanned 115 bytes (state at 112, `ways[0]` at 0), so
/// the state byte was always in a different line from `ways[0]`.
/// `slot_is_compact` asserts these offsets, so a future field cannot silently
/// push the hot prefix across the line.
#[repr(C)]
#[derive(Debug, Clone)]
pub struct InlineCacheSlot {
    /// Hot prefix — the state bytes are the FIRST fields so that a
    /// monomorphic hit reads them, `exact_long_key`'s discriminant and
    /// `ways[0]`, from one cache line.
    state: IcStateKind,
    /// Terminal: this site never probes again (see `FRUITLESS_MISS_LIMIT`).
    disabled: bool,
    /// Consecutive fruitless probes; reset by any hit or successful learn.
    fruitless: u8,
    /// Exact key shared by all ways at a long constant-key site.
    ///
    /// SOUNDNESS, not a cache: a 32-bit fingerprint cannot prove that two
    /// long keys differ, and a way is unique per `(owner, shape)`, so a
    /// collision would answer a different key's slot — a wrong offset, hence
    /// a wrong value. Storing the key once per SITE (16 B) instead of making
    /// every way carry 64-bit exactness is the cheap form of the same proof;
    /// see `constant_long_keys_reject_a_real_fingerprint_collision`.
    exact_long_key: Option<Box<str>>,
    /// Set-associative ways; `shape_id == 0` marks a free way.
    ways: [OwnDataSiteEntry; IC_WAYS],
}

impl Default for InlineCacheSlot {
    fn default() -> Self {
        Self::new()
    }
}

impl InlineCacheSlot {
    pub fn new() -> Self {
        InlineCacheSlot {
            state: IcStateKind::Uninitialized,
            disabled: false,
            fruitless: 0,
            ways: [OwnDataSiteEntry::EMPTY; IC_WAYS],
            exact_long_key: None,
        }
    }

    pub fn state(&self) -> IcStateKind {
        self.state
    }

    /// True when this site is megamorphic: it caches nothing and every
    /// `lookup` misses to the generic helper.
    pub fn is_megamorphic(&self) -> bool {
        self.state == IcStateKind::Megamorphic
    }

    /// True when this site has gone terminal and never probes again.
    pub fn is_disabled(&self) -> bool {
        self.disabled
    }

    /// The cached entry for `(heap_owner, shape_id, key)`, if any.
    ///
    /// A hit still runs the full guard sequence at the call site: this is the
    /// payload lookup, not the guard.
    #[inline]
    pub fn lookup(&self, heap_owner: u64, shape_id: u32, key: &str) -> Option<OwnDataSiteEntry> {
        // ONE test on the hot state byte. Monomorphic is the dominant case on
        // every measured workload; a fractional state byte cannot be
        // monomorphic, and every other state (uninitialized, terminal,
        // polymorphic, megamorphic) is decided in the outlined tail. The
        // previous form tested `disabled`, `Uninitialized`, `Megamorphic` and
        // finally `Monomorphic` in sequence — four branches on the same byte
        // for a monomorphic hit.
        if self.state == IcStateKind::Monomorphic {
            return self.lookup_mono(heap_owner, shape_id, key);
        }
        self.lookup_other(heap_owner, shape_id, key)
    }

    /// Monomorphic hit path.
    ///
    /// The guards run cheapest-first: two integer compares reject a
    /// shape/owner mismatch before any key work, and the exact-key compare is
    /// an inlined fixed-width compare rather than a `memcmp` call through
    /// `str == &str`. Both forms compare the ENTIRE key, so a hash collision
    /// can never select the wrong slot.
    #[inline]
    fn lookup_mono(&self, heap_owner: u64, shape_id: u32, key: &str) -> Option<OwnDataSiteEntry> {
        // A learned first way is always slot zero, so the monomorphic path
        // never constructs an iterator or walks four ways. A shape/owner
        // mismatch, an unlearned way and a terminal site all miss; the caller
        // then repeats every dynamic object/GC guard.
        let e = self.ways[0];
        if e.shape_id != shape_id || e.heap_owner != heap_owner || !e.is_used() || self.disabled {
            return None;
        }
        // A constant property site has one key across all its ways.
        if let Some(known) = self.exact_long_key.as_deref() {
            if known.len() != key.len()
                || !crate::vm::ops_objects::inline_bytes_eq(known.as_bytes(), key.as_bytes())
            {
                return None;
            }
            return Some(e);
        }
        e.key_matches(heap_owner, key).then_some(e)
    }

    /// Every non-monomorphic state: uninitialized, terminal, polymorphic and
    /// megamorphic. Out of line so the monomorphic path stays small enough to
    /// inline into the interpreter's property site.
    #[inline(never)]
    fn lookup_other(&self, heap_owner: u64, shape_id: u32, key: &str) -> Option<OwnDataSiteEntry> {
        if self.disabled
            || self.state == IcStateKind::Uninitialized
            || self.state == IcStateKind::Megamorphic
        {
            return None;
        }
        // A constant property site has one key across all its ways. Compare
        // long keys exactly once, avoiding the byte-by-byte FNV hash on hits.
        self.lookup_poly(heap_owner, shape_id, key)
    }

    /// The polymorphic tail of [`Self::lookup`], kept out of line so the
    /// monomorphic hot path stays small enough to inline into the
    /// interpreter's property site.
    #[inline(never)]
    fn lookup_poly(
        &self,
        heap_owner: u64,
        shape_id: u32,
        key: &str,
    ) -> Option<OwnDataSiteEntry> {
        let exact = match self.exact_long_key.as_deref() {
            Some(known) => {
                if known.len() != key.len()
                    || !crate::vm::ops_objects::inline_bytes_eq(known.as_bytes(), key.as_bytes())
                {
                    return None;
                }
                true
            }
            None => false,
        };
        // Shape zero marks an unoccupied way; reject the sentinel before
        // scanning polymorphic ways, without adding a branch to monomorphic hits.
        if shape_id == 0 {
            return None;
        }
        // A polymorphic miss checks every learned way. In particular, never
        // assume a matching shape also matches another heap's owner/key.
        for &e in &self.ways {
            if e.shape_id == shape_id && e.heap_owner == heap_owner
                && (exact || e.key_matches(heap_owner, key)) {
                return Some(e);
            }
        }
        None
    }

    /// Learn `entry`. Returns false when the site refuses to learn (it is
    /// megamorphic, or every way is taken by a different `(owner, shape)`).
    ///
    /// Replacement policy: an existing way for the same `(owner, shape)` is
    /// refreshed in place; otherwise the LOWEST-indexed free way is taken, and
    /// when none is free the oldest way (index 0) is evicted — the same
    /// "newest first" discipline the TLS own-slot cache uses.
    pub fn learn(&mut self, entry: OwnDataSiteEntry) -> bool {
        // The unbound API may mix keys, so use the fingerprint guard.
        self.exact_long_key = None;
        self.learn_entry(entry)
    }

    /// Learn a constant-site key. Changing the key discards the old ways.
    pub fn learn_for_key(&mut self, entry: OwnDataSiteEntry, key: &str) -> bool {
        if !entry.is_used() || !entry.key_matches(entry.heap_owner, key)
            || self.disabled || self.state == IcStateKind::Megamorphic
        {
            return false;
        }
        if key.len() > 4 {
            if self.exact_long_key.as_deref() != Some(key) {
                self.invalidate_all();
                self.exact_long_key = Some(key.into());
            }
        } else if self.exact_long_key.is_some() {
            self.invalidate_all();
        }
        self.learn_entry(entry)
    }

    fn learn_entry(&mut self, entry: OwnDataSiteEntry) -> bool {
        if !entry.is_used() || self.state == IcStateKind::Megamorphic || self.disabled {
            return false;
        }
        for way in self.ways.iter_mut() {
            if way.is_used() && way.shape_id == entry.shape_id && way.heap_owner == entry.heap_owner
            {
                *way = entry;
                self.state = IcStateKind::Polymorphic;
                self.fruitless = 0;
                return true;
            }
        }
        let free = self.ways.iter().position(|w| !w.is_used());
        let idx = match free {
            Some(i) => i,
            None => {
                // Bound exceeded: megamorphic. No per-shape entry is kept —
                // the fallback is the generic helper call.
                self.state = IcStateKind::Megamorphic;
                self.fruitless = 0;
                return false;
            }
        };
        self.ways[idx] = entry;
        let filled = self.ways.iter().filter(|w| w.is_used()).count();
        self.state = if filled <= 1 {
            IcStateKind::Monomorphic
        } else {
            IcStateKind::Polymorphic
        };
        self.fruitless = 0;
        true
    }

    /// Record a probe that neither hit nor learned anything.
    ///
    /// Returns true when this probe is the one that takes the site terminal
    /// (`FRUITLESS_MISS_LIMIT` reached); the caller then also clears the
    /// function's flat-PC entry so the site is not even resolved again.
    pub fn note_fruitless_miss(&mut self) -> bool {
        if self.disabled {
            return false;
        }
        self.fruitless = self.fruitless.saturating_add(1);
        if self.fruitless >= FRUITLESS_MISS_LIMIT {
            self.disabled = true;
            return true;
        }
        false
    }

    /// True when [`Self::learn`] would actually keep an entry for
    /// `(heap_owner, shape_id)`.
    ///
    /// The caller checks this BEFORE deriving the slot, so a site that is
    /// already megamorphic (or whose every way is taken by a different
    /// `(owner, shape)`) never pays the derivation cost on a miss. A miss at
    /// such a site costs one guard compare and then runs the unchanged
    /// generic lane — exactly the pre-optimisation behaviour.
    #[inline]
    pub fn can_learn(&self, heap_owner: u64, shape_id: u32) -> bool {
        if shape_id == 0 || self.disabled || self.state == IcStateKind::Megamorphic {
            return false;
        }
        self.ways
            .iter()
            .filter(|e| e.is_used())
            .any(|e| e.heap_owner == heap_owner && e.shape_id == shape_id)
            || self.ways.iter().any(|w| !w.is_used())
    }

    /// Drop every cached entry (module/world change, isolate teardown).
    pub fn invalidate_all(&mut self) {
        self.ways = [OwnDataSiteEntry::EMPTY; IC_WAYS];
        self.exact_long_key = None;
        self.state = IcStateKind::Uninitialized;
        self.fruitless = 0;
        self.disabled = false;
    }

    /// The shared C2 guard kinds this site's direct-offset terminal is
    /// licensed by, in canonical cheap-first order.
    ///
    /// This is `guard_recipes::REQUIRED_DIRECT_GUARDS` minus `PrototypeDeps`:
    /// an own-DATA terminal never reads the prototype chain, so that
    /// dependency is vacuous rather than unproven. Every kind listed here is
    /// realized by a real runtime check on every access — `NonNull` and
    /// `ExactShape` by the entry's `(heap owner, shape id)` compare,
    /// `OwnDataProperty` by the exact-key compare plus the slot's existence,
    /// `StableDescriptor` by the per-object descriptor/attr re-check, and
    /// `NoUnknownCall` by the absence of any guest effect between the guard
    /// and the terminal (the fast lane runs no user code).
    pub fn admitted_guard_kinds() -> &'static [PropertyGuardKind] {
        &[
            PropertyGuardKind::NonNull,
            PropertyGuardKind::ExactShape,
            PropertyGuardKind::OwnDataProperty,
            PropertyGuardKind::StableDescriptor,
            PropertyGuardKind::NoUnknownCall,
        ]
    }

    /// The generic fallback this site degrades to (the C2 retry rule): the
    /// canonical semantic helper, which is always sound.
    pub fn fallback_recipe(store: bool) -> PropertyGuardRecipe {
        PropertyGuardRecipe::helper_fallback(
            if store {
                HelperId::SetProperty
            } else {
                HelperId::GetProperty
            },
            0,
        )
    }

    /// The terminal this site runs once every admitted guard has passed.
    pub fn terminal_name(entry: &OwnDataSiteEntry, store: bool) -> String {
        let _ = entry;
        if store {
            format!("direct-store@{}", entry.slot)
        } else {
            format!("direct-load@{}", entry.slot)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(n: u16) -> ShapeId {
        ShapeId(n)
    }

    fn load(offset: usize) -> IcHandlerKind {
        IcHandlerKind::LoadOffset {
            offset,
            recipe: test_recipe(),
        }
    }

    fn test_recipe() -> GuardRecipe {
        GuardRecipe {
            guards: vec![],
            terminal: TerminalAction::LoadOffset {
                base: crate::ir::pcssa::ids::ValueId(0),
                offset: 0,
            },
            deopt_continuation: 0,
        }
    }

    // --- monomorphic ---

    #[test]
    fn monomorphic_same_shape_hit_twice_is_one_entry_fast_path() {
        let mut site = IcSite::new();
        assert_eq!(site.state_kind(), IcStateKind::Uninitialized);
        // First access: miss -> slow path -> record.
        assert_eq!(site.lookup(shape(1)), None);
        site.record(shape(1), load(8));
        assert_eq!(site.state_kind(), IcStateKind::Monomorphic);
        // Same shape twice more: both hits, still exactly one cached entry.
        assert_eq!(site.lookup(shape(1)), Some(load(8)));
        assert_eq!(site.lookup(shape(1)), Some(load(8)));
        match site.state() {
            IcState::Monomorphic { shape: s, handler, recipe: _ } => {
                assert_eq!(*s, shape(1));
                assert_eq!(*handler, load(8));
            }
            other => panic!("expected monomorphic, got {:?}", other),
        }
        assert_eq!(site.guard_shapes(), vec![shape(1)]);
        assert_eq!(site.hits(), 2);
        assert_eq!(site.misses(), 1);
    }

    #[test]
    fn monomorphic_re_record_same_shape_refreshes_handler_stays_mono() {
        let mut site = IcSite::new();
        site.record(shape(1), load(8));
        // Same shape re-learned (e.g. after a prototype-dependency
        // invalidation): handler refreshes, state stays monomorphic.
        site.record(shape(1), load(16));
        assert_eq!(site.state_kind(), IcStateKind::Monomorphic);
        assert_eq!(site.lookup(shape(1)), Some(load(16)));
        assert_eq!(site.guard_shapes().len(), 1);
    }

    // --- polymorphic ---

    #[test]
    fn polymorphic_up_to_bound_stays_poly_and_all_shapes_hit() {
        let mut site = IcSite::new();
        site.record(shape(1), load(8));
        for i in 2..=(POLY_MAX_ENTRIES as u16) {
            site.record(shape(i), load(8 * i as usize));
        }
        assert_eq!(site.state_kind(), IcStateKind::Polymorphic);
        match site.state() {
            IcState::Polymorphic { entries } => assert_eq!(entries.len(), POLY_MAX_ENTRIES),
            other => panic!("expected polymorphic, got {:?}", other),
        }
        // Every cached shape takes the fast path.
        for i in 1..=(POLY_MAX_ENTRIES as u16) {
            assert_eq!(site.lookup(shape(i)), Some(load(8 * i as usize)));
        }
        assert_eq!(site.guard_shapes().len(), POLY_MAX_ENTRIES);
        assert_eq!(site.hits(), POLY_MAX_ENTRIES as u64);
    }

    #[test]
    fn polymorphic_re_record_existing_shape_replaces_handler_without_growing() {
        let mut site = IcSite::new();
        site.record(shape(1), load(8));
        site.record(shape(2), load(16));
        site.record(shape(1), load(24)); // refresh existing entry
        match site.state() {
            IcState::Polymorphic { entries } => {
                assert_eq!(entries.len(), 2);
                assert!(entries.iter().any(|(s, h, _)| *s == shape(1) && *h == load(24)));
            }
            other => panic!("expected polymorphic, got {:?}", other),
        }
        assert_eq!(site.lookup(shape(1)), Some(load(24)));
        assert_eq!(site.lookup(shape(2)), Some(load(16)));
    }

    // --- megamorphic ---

    #[test]
    fn beyond_bound_goes_megamorphic_and_every_lookup_misses() {
        let mut site = IcSite::new();
        for i in 1..=(POLY_MAX_ENTRIES as u16) {
            site.record(shape(i), load(8));
        }
        assert_eq!(site.state_kind(), IcStateKind::Polymorphic);
        // One more distinct shape exceeds the bound -> megamorphic.
        site.record(shape(99), load(8));
        assert_eq!(site.state_kind(), IcStateKind::Megamorphic);
        // Megamorphic keeps no per-shape entries: every lookup misses, so the
        // caller takes the generic semantic helper (the fallback). No panic.
        for i in 1..=(POLY_MAX_ENTRIES as u16) {
            assert_eq!(site.lookup(shape(i)), None);
        }
        assert_eq!(site.lookup(shape(99)), None);
        assert!(site.guard_shapes().is_empty());
        assert_eq!(site.misses(), (POLY_MAX_ENTRIES + 1) as u64);
        // Recording into megamorphic stays megamorphic.
        site.record(shape(100), load(8));
        assert_eq!(site.state_kind(), IcStateKind::Megamorphic);
        assert_eq!(site.lookup(shape(100)), None);
    }

    // --- invalidation (shape transition) ---

    #[test]
    fn invalidate_shape_drops_stale_entries_and_degrades() {
        let mut site = IcSite::new();
        site.record(shape(1), load(8));
        site.record(shape(2), load(16));
        assert_eq!(site.state_kind(), IcStateKind::Polymorphic);
        site.invalidate_shape(shape(1));
        // Degrades to monomorphic on the surviving entry.
        assert_eq!(site.state_kind(), IcStateKind::Monomorphic);
        assert_eq!(site.lookup(shape(1)), None); // stale entry gone -> miss
        assert_eq!(site.lookup(shape(2)), Some(load(16)));
        site.invalidate_shape(shape(2));
        assert_eq!(site.state_kind(), IcStateKind::Uninitialized);
        assert!(site.guard_shapes().is_empty());
    }

    #[test]
    fn invalidate_shape_on_matching_mono_resets_to_uninitialized() {
        let mut site = IcSite::new();
        site.record(shape(7), load(8));
        site.invalidate_shape(shape(7));
        assert_eq!(site.state_kind(), IcStateKind::Uninitialized);
        assert_eq!(site.lookup(shape(7)), None);
    }

    #[test]
    fn invalidate_shape_keeps_unrelated_mono_entry() {
        let mut site = IcSite::new();
        site.record(shape(7), load(8));
        site.invalidate_shape(shape(8)); // not cached: no-op on the state
        assert_eq!(site.state_kind(), IcStateKind::Monomorphic);
        assert_eq!(site.lookup(shape(7)), Some(load(8)));
    }

    #[test]
    fn invalidate_all_resets_state_but_guard_stays_required() {
        let mut site = IcSite::new();
        site.record(shape(1), load(8));
        site.record(shape(2), load(16));
        site.invalidate_all();
        assert_eq!(site.state_kind(), IcStateKind::Uninitialized);
        assert_eq!(site.lookup(shape(1)), None);
        assert!(site.requires_guard());
    }

    // --- miss -> slow path -> repopulate ---

    #[test]
    fn miss_then_record_repopulates_fast_path() {
        let mut site = IcSite::new();
        assert_eq!(site.lookup(shape(3)), None); // miss -> generic helper
        assert_eq!(site.misses(), 1);
        site.record(shape(3), IcHandlerKind::CallTarget { target: FId(42), recipe: test_recipe() });
        assert_eq!(
            site.lookup(shape(3)),
            Some(IcHandlerKind::CallTarget { target: FId(42), recipe: test_recipe() })
        );
        assert_eq!(site.hits(), 1);
        assert_eq!(site.hit_rate(), 0.5);
    }

    // --- invariant 5: an IC entry is never a certificate ---

    #[test]
    fn requires_guard_is_true_in_every_state_even_after_many_hits() {
        let mut site = IcSite::new();
        assert!(site.requires_guard());
        site.record(shape(1), load(8));
        assert!(site.requires_guard());
        site.record(shape(2), load(16));
        assert!(site.requires_guard());
        for i in 3..=(POLY_MAX_ENTRIES as u16 + 1) {
            site.record(shape(i), load(8));
        }
        assert_eq!(site.state_kind(), IcStateKind::Megamorphic);
        assert!(site.requires_guard());
        for _ in 0..1000 {
            let _ = site.lookup(shape(1));
        }
        assert!(site.requires_guard());
        site.invalidate_all();
        assert!(site.requires_guard());
    }

    // --- determinism ---

    #[test]
    fn same_access_sequence_yields_identical_ic_state() {
        fn run() -> IcSite {
            let mut site = IcSite::new();
            let seq = [1u16, 2, 1, 3, 2, 4, 1, 5, 2, 3];
            for &s in &seq {
                if site.lookup(shape(s)).is_none() {
                    site.record(shape(s), load(s as usize));
                }
            }
            site.invalidate_shape(shape(2));
            site
        }
        let a = run();
        let b = run();
        assert_eq!(a.state(), b.state());
        assert_eq!(a.hits(), b.hits());
        assert_eq!(a.misses(), b.misses());
        assert_eq!(a.transition_count(), b.transition_count());
        assert_eq!(a.guard_shapes(), b.guard_shapes());
    }

    // --- transition log bound ---

    #[test]
    fn transition_log_is_bounded_at_max() {
        let mut site = IcSite::new();
        for i in 0..200u16 {
            site.record(shape(i % 3 + 1), load(8));
            site.invalidate_all();
        }
        assert!(site.transition_count() <= 64);
    }

    // --- site table ---

    #[test]
    fn site_table_creates_and_addresses_sites_by_id() {
        let mut table = IcSiteTable::new();
        assert!(table.is_empty());
        assert!(table.get(SiteId(0)).is_none());
        table.site(SiteId(5)).record(shape(1), load(8));
        assert_eq!(table.len(), 6);
        assert_eq!(
            table.get(SiteId(5)).unwrap().state_kind(),
            IcStateKind::Monomorphic
        );
        assert_eq!(
            table.get(SiteId(0)).unwrap().state_kind(),
            IcStateKind::Uninitialized
        );
    }

    #[test]
    fn site_table_invalidate_shape_reaches_every_site() {
        let mut table = IcSiteTable::new();
        table.site(SiteId(0)).record(shape(1), load(8));
        table.site(SiteId(1)).record(shape(1), load(16));
        table.site(SiteId(2)).record(shape(2), load(8));
        table.invalidate_shape(shape(1));
        assert_eq!(
            table.get(SiteId(0)).unwrap().state_kind(),
            IcStateKind::Uninitialized
        );
        assert_eq!(
            table.get(SiteId(1)).unwrap().state_kind(),
            IcStateKind::Uninitialized
        );
        assert_eq!(
            table.get(SiteId(2)).unwrap().state_kind(),
            IcStateKind::Monomorphic
        );
        table.invalidate_all();
        assert_eq!(
            table.get(SiteId(2)).unwrap().state_kind(),
            IcStateKind::Uninitialized
        );
    }

    #[test]
    fn hit_rate_is_zero_before_any_access() {
        let site = IcSite::new();
        assert_eq!(site.hit_rate(), 0.0);
        assert_eq!(site.hits(), 0);
        assert_eq!(site.misses(), 0);
    }

    // --- site-table capacity bound (unbounded-growth hole fix) ---

    #[test]
    fn site_id_u32_max_does_not_allocate_and_returns_overflow_site() {
        let mut table = IcSiteTable::new();
        assert_eq!(table.capacity(), DEFAULT_SITE_CAPACITY);
        // The reported hole: SiteId(u32::MAX) used to grow the Vec toward
        // ~4.3e9 entries (~300 GB) -> OOM/abort. Now it aliases the shared
        // overflow site and the table does not grow at all.
        assert!(table.site(SiteId(u32::MAX)).is_megamorphic());
        assert_eq!(table.len(), 0);
        assert!(table.is_empty());
        assert!(table.get(SiteId(u32::MAX)).is_none());
        // The overflow site still requires a guard (invariant 5) and every
        // lookup misses to the generic helper.
        let s = table.site(SiteId(u32::MAX));
        assert!(s.requires_guard());
        assert_eq!(s.lookup(shape(1)), None);
        assert!(s.guard_shapes().is_empty());
        assert!(s.is_megamorphic());
    }

    #[test]
    fn site_beyond_capacity_aliases_one_shared_megamorphic_overflow_site() {
        let mut table = IcSiteTable::new_with_capacity(4);
        assert_eq!(table.capacity(), 4);
        for i in 0..4u32 {
            table.site(SiteId(i)).record(shape(1), load(8 * i as usize));
        }
        assert_eq!(table.len(), 4);
        // Ids at and beyond the capacity all resolve to the same overflow
        // site, and the table does not grow.
        assert!(table.site(SiteId(4)).is_megamorphic());
        assert!(table.site(SiteId(u32::MAX)).is_megamorphic());
        assert_eq!(table.len(), 4);
        assert!(table.get(SiteId(4)).is_none());
        // The overflow site never caches a handler: record keeps it
        // megamorphic and every lookup misses — the generic helper runs.
        table.site(SiteId(4)).record(shape(9), load(72));
        assert!(table.site(SiteId(4)).is_megamorphic());
        assert_eq!(table.site(SiteId(4)).lookup(shape(9)), None);
        assert_eq!(table.site(SiteId(u32::MAX)).lookup(shape(9)), None);
        // Both overflow ids are literally one site: misses accumulate on it.
        assert_eq!(table.site(SiteId(4)).misses(), 2);
        // Real sites are unaffected by overflow traffic.
        assert_eq!(table.site(SiteId(0)).lookup(shape(1)), Some(load(0)));
        assert_eq!(table.len(), 4);
    }

    #[test]
    fn capacity_is_respected_under_two_million_site_requests() {
        // Small cap: 2M requests, the table stays at the cap, fast.
        let mut table = IcSiteTable::new_with_capacity(4096);
        for i in 0..2_000_000u32 {
            let _ = table.site(SiteId(i));
        }
        assert_eq!(table.len(), 4096);
        assert!(table.len() <= table.capacity());
        assert_eq!(table.site(SiteId(1_999_999)).lookup(shape(1)), None);
        assert_eq!(table.len(), 4096);

        // Default cap: 2M huge ids, the table never grows at all.
        let mut def = IcSiteTable::new();
        for i in 0..2_000_000u32 {
            let _ = def.site(SiteId(u32::MAX - i));
        }
        assert_eq!(def.len(), 0);
        assert!(def.site(SiteId(u32::MAX)).is_megamorphic());
    }

    #[test]
    fn invalidate_all_keeps_the_overflow_site_megamorphic() {
        let mut table = IcSiteTable::new_with_capacity(2);
        table.site(SiteId(0)).record(shape(1), load(8));
        assert!(table.site(SiteId(50)).is_megamorphic());
        table.invalidate_all();
        assert_eq!(
            table.get(SiteId(0)).unwrap().state_kind(),
            IcStateKind::Uninitialized
        );
        // The overflow site is re-pinned on access: it never starts caching.
        assert!(table.site(SiteId(50)).is_megamorphic());
        table.site(SiteId(50)).record(shape(1), load(8));
        assert!(table.site(SiteId(50)).is_megamorphic());
        assert_eq!(table.site(SiteId(50)).lookup(shape(1)), None);
        assert!(table.overflow_site().is_megamorphic());
    }

    #[test]
    fn overflow_behavior_is_deterministic_across_runs() {
        fn run() -> (usize, IcStateKind, u64, u64, usize) {
            let mut table = IcSiteTable::new_with_capacity(8);
            for i in 0..8u32 {
                table
                    .site(SiteId(i))
                    .record(shape((i % 3 + 1) as u16), load(8 * i as usize));
            }
            table.site(SiteId(8)).record(shape(1), load(8));
            table.site(SiteId(u32::MAX)).record(shape(2), load(16));
            let _ = table.site(SiteId(100)).lookup(shape(1));
            let _ = table.site(SiteId(200)).lookup(shape(2));
            let ov = table.overflow_site();
            (
                table.len(),
                ov.state_kind(),
                ov.hits(),
                ov.misses(),
                ov.transition_count(),
            )
        }
        let a = run();
        let b = run();
        assert_eq!(a, b);
        assert_eq!(a.0, 8);
        assert_eq!(a.1, IcStateKind::Megamorphic);
        assert_eq!(a.2, 0); // megamorphic: no hits, ever
        assert_eq!(a.3, 2); // the two overflow lookups
        assert_eq!(a.4, 0); // pinned at construction: no transitions
    }

    #[test]
    fn is_megamorphic_distinguishes_megamorphic_from_uninitialized() {
        let mut site = IcSite::new();
        assert!(!site.is_megamorphic());
        assert!(site.guard_shapes().is_empty()); // same empty vec as mega...
        for i in 1..=(POLY_MAX_ENTRIES as u16 + 1) {
            site.record(shape(i), load(8));
        }
        assert!(site.is_megamorphic());
        assert_eq!(site.state_kind(), IcStateKind::Megamorphic);
        assert!(site.guard_shapes().is_empty()); // ...but NOT the same state
        // Uninitialized would have cached on record; megamorphic never does.
        site.record(shape(77), load(8));
        assert!(site.is_megamorphic());
        assert_eq!(site.lookup(shape(77)), None);
    }

    #[test]
    fn test_ic_miss_retry_generic() {
        // Test that a miss at an IC site falls back to the generic helper
        // and then records the result for future fast-path access.
        let mut site = IcSite::new();
        
        // Initial state: uninitialized, lookup misses
        assert_eq!(site.lookup(shape(1)), None);
        assert_eq!(site.misses(), 1);
        assert_eq!(site.hits(), 0);
        
        // Record the result from the generic helper
        site.record(shape(1), load(16));
        
        // Now the same shape should hit the fast path
        assert_eq!(site.lookup(shape(1)), Some(load(16)));
        assert_eq!(site.hits(), 1);
        assert_eq!(site.misses(), 1);
        
        // A different shape still misses (guard compares)
        assert_eq!(site.lookup(shape(2)), None);
        assert_eq!(site.misses(), 2);
        
        // Record the second shape
        site.record(shape(2), load(24));
        
        // Both shapes now hit
        assert_eq!(site.lookup(shape(1)), Some(load(16)));
        assert_eq!(site.lookup(shape(2)), Some(load(24)));
        assert_eq!(site.hits(), 3);
        assert_eq!(site.misses(), 2);
    }

    #[test]
    fn test_ic_megamorphic_fallback() {
        // Test that a megamorphic site always falls back to the generic helper
        let mut site = IcSite::new();
        
        // Drive the site to megamorphic by exceeding POLY_MAX_ENTRIES
        for i in 1..=(POLY_MAX_ENTRIES as u16 + 1) {
            site.record(shape(i), load(8 * i as usize));
        }
        
        assert_eq!(site.state_kind(), IcStateKind::Megamorphic);
        assert!(site.is_megamorphic());
        
        // In megamorphic state, EVERY lookup misses to the generic helper
        for i in 1..=(POLY_MAX_ENTRIES as u16 + 1) {
            assert_eq!(site.lookup(shape(i)), None);
        }
        assert_eq!(site.lookup(shape(999)), None);
        
        // The guard is still required (invariant 5)
        assert!(site.requires_guard());
        
        // Recording more shapes keeps it megamorphic
        site.record(shape(100), load(800));
        assert_eq!(site.state_kind(), IcStateKind::Megamorphic);
        assert_eq!(site.lookup(shape(100)), None);
        
        // Misses are counted, hits stay at zero
        assert!(site.misses() > 0);
        assert_eq!(site.hits(), 0);
    }

    // --- M2 VM IC Integration tests ---

    #[test]
    fn test_ic_monomorphic_transition() {
        // uninitialized → monomorphic on first hit
        let mut site = IcSite::new();
        assert_eq!(site.state_kind(), IcStateKind::Uninitialized);
        
        let handler = IcHandlerKind::LoadOffset { offset: 8, recipe: test_recipe() };
        site.record(shape(1), handler);
        
        assert_eq!(site.state_kind(), IcStateKind::Monomorphic);
        assert_eq!(site.guard_shapes(), vec![shape(1)]);
    }

    #[test]
    fn test_ic_polymorphic_transition() {
        // monomorphic → polymorphic on second shape
        let mut site = IcSite::new();
        site.record(shape(1), load(8));
        assert_eq!(site.state_kind(), IcStateKind::Monomorphic);
        
        site.record(shape(2), load(16));
        assert_eq!(site.state_kind(), IcStateKind::Polymorphic);
        
        match site.state() {
            IcState::Polymorphic { entries } => {
                assert_eq!(entries.len(), 2);
                assert!(entries.iter().any(|(s, _, _)| *s == shape(1)));
                assert!(entries.iter().any(|(s, _, _)| *s == shape(2)));
            }
            _ => panic!("expected polymorphic"),
        }
    }

    #[test]
    fn test_ic_megamorphic_transition() {
        // polymorphic → megamorphic on 5th shape (POLY_MAX_ENTRIES = 4)
        let mut site = IcSite::new();
        for i in 1..=(POLY_MAX_ENTRIES as u16) {
            site.record(shape(i), load(8 * i as usize));
        }
        assert_eq!(site.state_kind(), IcStateKind::Polymorphic);
        
        // 5th shape triggers megamorphic
        site.record(shape(99), load(8));
        assert_eq!(site.state_kind(), IcStateKind::Megamorphic);
        assert!(site.is_megamorphic());
    }

    #[test]
    fn test_ic_execute_monomorphic() {
        // monomorphic executes guard recipe directly
        let mut site = IcSite::new();
        site.record(shape(1), load(8));
        
        // Lookup should hit
        let result = site.lookup(shape(1));
        assert!(result.is_some());
        assert_eq!(site.hits(), 1);
        assert_eq!(site.misses(), 0);
    }

    #[test]
    fn test_ic_execute_polymorphic() {
        // polymorphic tries each recipe in order
        let mut site = IcSite::new();
        site.record(shape(1), load(8));
        site.record(shape(2), load(16));
        site.record(shape(3), load(24));
        
        // All three shapes should hit
        assert_eq!(site.lookup(shape(1)), Some(load(8)));
        assert_eq!(site.lookup(shape(2)), Some(load(16)));
        assert_eq!(site.lookup(shape(3)), Some(load(24)));
        assert_eq!(site.hits(), 3);
        assert_eq!(site.misses(), 0);
        
        // Unknown shape misses
        assert_eq!(site.lookup(shape(99)), None);
        assert_eq!(site.misses(), 1);
    }

    #[test]
    fn test_ic_megamorphic_fallback_m2() {
        // megamorphic always calls generic helper
        let mut site = IcSite::new();
        for i in 1..=(POLY_MAX_ENTRIES as u16 + 1) {
            site.record(shape(i), load(8 * i as usize));
        }
        assert_eq!(site.state_kind(), IcStateKind::Megamorphic);
        
        // Every lookup misses
        for i in 1..=(POLY_MAX_ENTRIES as u16 + 1) {
            assert_eq!(site.lookup(shape(i)), None);
        }
        assert_eq!(site.lookup(shape(999)), None);
        
        // Guard still required
        assert!(site.requires_guard());
        assert_eq!(site.hits(), 0);
    }

    #[test]
    fn test_transition_monomorphic_to_polymorphic() {
        let mut site = IcSite::new();
        site.record(shape(1), load(8));
        assert_eq!(site.state_kind(), IcStateKind::Monomorphic);
        
        let new_handler = IcHandler {
            recipe: test_recipe(),
            shape_id: Some(shape(2)),
            handler_fn: generic_handler_fn,
        };
        transition_monomorphic_to_polymorphic(&mut site, shape(2), new_handler);
        
        assert_eq!(site.state_kind(), IcStateKind::Polymorphic);
        match site.state() {
            IcState::Polymorphic { entries } => {
                assert_eq!(entries.len(), 2);
            }
            _ => panic!("expected polymorphic"),
        }
    }

    #[test]
    fn test_transition_polymorphic_to_megamorphic() {
        let mut site = IcSite::new();
        for i in 1..=(POLY_MAX_ENTRIES as u16) {
            site.record(shape(i), load(8 * i as usize));
        }
        assert_eq!(site.state_kind(), IcStateKind::Polymorphic);
        
        transition_polymorphic_to_megamorphic(&mut site);
        
        assert_eq!(site.state_kind(), IcStateKind::Megamorphic);
        assert!(site.is_megamorphic());
    }

    #[test]
    fn test_ic_handler_struct() {
        let recipe = test_recipe();
        let handler = IcHandler {
            recipe: recipe.clone(),
            shape_id: Some(shape(42)),
            handler_fn: generic_handler_fn,
        };
        
        assert_eq!(handler.shape_id, Some(shape(42)));
        // Function pointer equality is not directly testable in this context
        // Just verify the handler was created
        assert!(handler.handler_fn as usize != 0);
    }

    #[test]
    fn test_jxvalue_variants() {
        let vals = [
            JXValue::Undefined,
            JXValue::Null,
            JXValue::Boolean(true),
            JXValue::Int32(42),
            JXValue::Float64(3.14),
            JXValue::String(1),
            JXValue::Object(2),
            JXValue::BigInt(123),
        ];
        
        assert_eq!(vals[0], JXValue::Undefined);
        assert_eq!(vals[1], JXValue::Null);
        assert_eq!(vals[2], JXValue::Boolean(true));
        assert_eq!(vals[3], JXValue::Int32(42));
        assert_eq!(vals[4], JXValue::Float64(3.14));
        assert_eq!(vals[5], JXValue::String(1));
        assert_eq!(vals[6], JXValue::Object(2));
        assert_eq!(vals[7], JXValue::BigInt(123));
    }

    // -----------------------------------------------------------------------
    // Hardening-wave tests (2026-11-19): stale-cache rejection under shape
    // churn and repeated megamorphic/invalidation cycles.
    // -----------------------------------------------------------------------

    /// A shape that was invalidated must never hit again, no matter how the
    /// site is re-recorded afterwards — a stale hit is a wrong answer, not a
    /// slow path. Churn: fill to polymorphic, invalidate one shape, record a
    /// fresh one, exceed the bound -> megamorphic, invalidate all, re-learn.
    #[test]
    fn invalidated_shape_never_hits_again_under_churn() {
        let mut site = IcSite::new();
        for i in 1..=(POLY_MAX_ENTRIES as u16) {
            site.record(shape(i), load(8 * i as usize));
        }
        assert_eq!(site.state_kind(), IcStateKind::Polymorphic);
        site.invalidate_shape(shape(2));
        // The stale shape misses; the others still hit.
        assert_eq!(site.lookup(shape(2)), None);
        for i in 1..=(POLY_MAX_ENTRIES as u16) {
            if i != 2 {
                assert_eq!(site.lookup(shape(i)), Some(load(8 * i as usize)));
            }
        }
        // A fresh shape re-uses the slot the invalidated entry vacated: the
        // bound is on *live* entries (feedback is bounded and reclaimable —
        // an invalidated entry is dead, so its slot is free, which is what
        // `invalidate_shape_drops_stale_entries_and_degrades` pins). Four
        // live entries is therefore still polymorphic, and the stale shape
        // still misses even though its slot was handed to someone else.
        site.record(shape(50), load(400));
        assert_eq!(site.state_kind(), IcStateKind::Polymorphic);
        assert_eq!(
            site.lookup(shape(2)),
            None,
            "stale shape must not hit after its slot was reused"
        );
        // A fifth distinct live shape exceeds the bound: megamorphic.
        site.record(shape(51), load(408));
        assert_eq!(site.state_kind(), IcStateKind::Megamorphic);
        assert_eq!(site.lookup(shape(2)), None, "stale shape must not hit in megamorphic either");
        // Full invalidation, then re-learn one shape: only that shape hits.
        site.invalidate_all();
        site.record(shape(7), load(56));
        assert_eq!(site.state_kind(), IcStateKind::Monomorphic);
        assert_eq!(site.lookup(shape(7)), Some(load(56)));
        assert_eq!(site.lookup(shape(2)), None);
        assert_eq!(site.lookup(shape(50)), None);
    }

    /// Repeated megamorphic -> invalidate -> re-learn cycles must stay
    /// consistent and deterministic: no panic, no stale handler, same final
    /// state every round.
    #[test]
    fn repeated_megamorphic_invalidation_cycles_stay_consistent() {
        for round in 0..200u16 {
            let mut site = IcSite::new();
            for i in 0..(POLY_MAX_ENTRIES as u16 + 2) {
                site.record(shape(i + 1), load(i as usize));
            }
            assert_eq!(site.state_kind(), IcStateKind::Megamorphic);
            // In megamorphic every lookup misses (generic fallback).
            for i in 0..(POLY_MAX_ENTRIES as u16 + 2) {
                assert_eq!(site.lookup(shape(i + 1)), None);
            }
            site.invalidate_all();
            assert_eq!(site.state_kind(), IcStateKind::Uninitialized);
            site.record(shape(9), load(72));
            assert_eq!(site.lookup(shape(9)), Some(load(72)));
            assert_eq!(site.lookup(shape(1)), None);
            assert_eq!(site.state_kind(), IcStateKind::Monomorphic);
            let _ = round;
        }
    }

    // ---- per-bytecode-site own-DATA inline cache ----

    fn entry(owner: u64, shape: u32, slot: usize, key: &str) -> OwnDataSiteEntry {
        OwnDataSiteEntry::new(owner, shape, slot, key)
    }

    #[test]
    fn site_slot_starts_uninitialized_and_learns_monomorphic() {
        let mut slot = InlineCacheSlot::new();
        assert_eq!(slot.state(), IcStateKind::Uninitialized);
        assert!(slot.lookup(1, 7, "x").is_none());
        assert!(slot.learn(entry(1, 7, 2, "x")));
        assert_eq!(slot.state(), IcStateKind::Monomorphic);
        assert_eq!(slot.lookup(1, 7, "x").map(|e| e.slot), Some(2));
    }

    #[test]
    fn site_slot_guard_rejects_every_mismatched_field() {
        let mut slot = InlineCacheSlot::new();
        assert!(slot.learn(entry(1, 7, 2, "value")));
        assert!(slot.lookup(2, 7, "value").is_none()); // wrong heap owner
        assert!(slot.lookup(1, 8, "value").is_none()); // wrong shape
        assert!(slot.lookup(1, 7, "valuf").is_none()); // same length, other bytes
        assert!(slot.lookup(1, 7, "val").is_none()); // wrong length
        assert_eq!(slot.lookup(1, 7, "value").map(|e| e.slot), Some(2));
    }

    #[test]
    fn site_slot_is_bounded_and_goes_megamorphic() {
        let mut slot = InlineCacheSlot::new();
        for i in 0..IC_WAYS as u32 {
            assert!(slot.learn(entry(1, 10 + i, i as usize, "k")));
        }
        assert_eq!(slot.state(), IcStateKind::Polymorphic);
        assert!(!slot.learn(entry(1, 99, 0, "k"))); // bound exceeded
        assert!(slot.is_megamorphic());
        assert!(!slot.learn(entry(1, 100, 0, "k"))); // terminal
        for i in 0..(IC_WAYS as u32 + 2) {
            assert!(slot.lookup(1, 10 + i, "k").is_none());
        }
        assert_eq!(slot.state(), IcStateKind::Megamorphic);
    }

    #[test]
    fn site_slot_refreshes_a_known_shape_in_place() {
        let mut slot = InlineCacheSlot::new();
        assert!(slot.learn(entry(1, 7, 2, "x")));
        assert!(slot.learn(entry(1, 8, 3, "x")));
        assert_eq!(slot.state(), IcStateKind::Polymorphic);
        assert!(slot.learn(entry(1, 7, 9, "x")));
        assert_eq!(slot.lookup(1, 7, "x").map(|e| e.slot), Some(9));
        assert_eq!(slot.lookup(1, 8, "x").map(|e| e.slot), Some(3));
        assert_eq!(slot.state(), IcStateKind::Polymorphic);
    }

    #[test]
    fn site_slot_invalidate_all_returns_to_uninitialized() {
        let mut slot = InlineCacheSlot::new();
        assert!(slot.learn(entry(1, 7, 2, "x")));
        assert!(slot.learn(entry(1, 8, 3, "x")));
        slot.invalidate_all();
        assert_eq!(slot.state(), IcStateKind::Uninitialized);
        assert!(slot.lookup(1, 7, "x").is_none());
        assert!(slot.learn(entry(1, 7, 4, "x")));
        assert_eq!(slot.state(), IcStateKind::Monomorphic);
    }

    #[test]
    fn site_slot_guard_vocabulary_is_the_shared_c2_set() {
        let kinds = InlineCacheSlot::admitted_guard_kinds();
        assert_eq!(
            kinds,
            &[
                PropertyGuardKind::NonNull,
                PropertyGuardKind::ExactShape,
                PropertyGuardKind::OwnDataProperty,
                PropertyGuardKind::StableDescriptor,
                PropertyGuardKind::NoUnknownCall,
            ]
        );
        for k in kinds {
            assert!(REQUIRED_DIRECT_GUARDS.contains(k));
        }
        let fb = InlineCacheSlot::fallback_recipe(false);
        assert!(fb.terminal_is_sound());
        assert_eq!(fb.terminal.name(), "helper:js.get_property");
        assert!(InlineCacheSlot::fallback_recipe(true).terminal_is_sound());
    }

    #[test]
    fn site_slot_terminal_name_reports_the_direct_offset() {
        let e = entry(1, 7, 5, "x");
        assert_eq!(InlineCacheSlot::terminal_name(&e, false), "direct-load@5");
        assert_eq!(InlineCacheSlot::terminal_name(&e, true), "direct-store@5");
    }

    #[test]
    fn fnv1a_is_stable_and_length_sensitive() {
        assert_eq!(fnv1a_32(b""), fnv1a_32(b""));
        assert_eq!(fnv1a_32(b"value"), fnv1a_32(b"value"));
        assert_ne!(fnv1a_32(b"value"), fnv1a_32(b"valuf"));
        assert_ne!(fnv1a_32(b"value"), fnv1a_32(b"val"));
    }

    #[test]
    fn constant_long_keys_reject_a_real_fingerprint_collision() {
        let a = "prop-9lblb5-1m3ikvm";
        let b = "prop-qp88i3-1x056ba";
        assert_eq!(site_key_fingerprint(a.as_bytes()), site_key_fingerprint(b.as_bytes()));
        let mut slot = InlineCacheSlot::new();
        assert!(slot.learn_for_key(entry(1, 7, 2, a), a));
        assert!(slot.learn_for_key(entry(1, 8, 3, a), a));
        assert_eq!(slot.lookup(1, 7, a).map(|e| e.slot), Some(2));
        assert!(slot.lookup(1, 7, b).is_none());
        assert!(slot.lookup(1, 8, b).is_none());
        assert!(slot.learn_for_key(entry(1, 7, 4, b), b));
        assert!(slot.lookup(1, 7, a).is_none());
        assert_eq!(slot.lookup(1, 7, b).map(|e| e.slot), Some(4));
    }

    #[test]
    fn empty_entries_cannot_be_learned_in_either_state() {
        let mut slot = InlineCacheSlot::new();
        assert!(!slot.learn(OwnDataSiteEntry::EMPTY));
        assert!(!slot.learn_for_key(OwnDataSiteEntry::EMPTY, ""));
        assert!(!slot.can_learn(0, 0));
        assert!(slot.lookup(0, 0, "").is_none());
        assert!(slot.learn(entry(1, 7, 2, "x")));
        assert!(slot.lookup(0, 0, "").is_none());
        assert!(slot.learn(entry(1, 8, 3, "x")));
        assert!(slot.lookup(0, 0, "").is_none());
    }

    #[test]
    fn long_keys_guard_on_length_and_hash() {
        // A key well past any inline buffer: the guard is length + 32-bit
        // hash, so a same-length key differing only in the last byte misses.
        let long = "a-very-long-property-name-that-exceeds-any-inline-buffer";
        assert!(long.len() > 32);
        let mut slot = InlineCacheSlot::new();
        assert!(slot.learn(entry(1, 7, 3, long)));
        assert_eq!(slot.lookup(1, 7, long).map(|e| e.slot), Some(3));
        let mut other = long.to_string();
        let bytes = unsafe { other.as_bytes_mut() };
        bytes[long.len() - 1] ^= 1;
        assert_ne!(other, long);
        assert_eq!(other.len(), long.len());
        assert!(slot.lookup(1, 7, &other).is_none());
        // The real key still hits.
        assert_eq!(slot.lookup(1, 7, long).map(|e| e.slot), Some(3));
    }

    #[test]
    fn a_free_way_is_never_mistaken_for_a_learned_fact() {
        // `shape_id == 0` marks a FREE way: no live object can carry shape id
        // 0 (`Heap::next_shape_id` starts at 1 and `get_shape(0)` is None), so
        // the sentinel can never name a real receiver. The invariant is that a
        // free way is unreadable from BOTH directions:
        //
        //  * a lookup must never answer with a free way (its `slot` field is
        //    the raw offset the direct-load/store terminal uses, so a free way
        //    answering would be a WRONG OFFSET, not a miss), and
        //  * the reserved id must never be learned, so no way is ever spent on
        //    it and `can_learn` fails closed for it.
        let mut slot = InlineCacheSlot::new();
        assert_eq!(slot.state(), IcStateKind::Uninitialized);
        // Fresh slot: all four ways are Free. Nothing matches — not the
        // sentinel shape, not a real shape, not the empty key.
        assert!(slot.lookup(0, 0, "").is_none());
        assert!(slot.lookup(0, 0, "anything").is_none());
        assert!(slot.lookup(7, 0, "x").is_none());
        // The reserved id is refused by the fail-closed guard in `can_learn`
        // and in `learn_entry`; the site stays uninitialized (no way burnt).
        assert!(!slot.can_learn(0, 0));
        assert!(!slot.learn(OwnDataSiteEntry::new(0, 0, 3, "x")));
        assert_eq!(slot.state(), IcStateKind::Uninitialized);
        assert!(slot.lookup(0, 0, "x").is_none());
        // A real shape IS learnable (a free way exists), and the free ways it
        // leaves behind stay unreadable in both states.
        assert!(slot.can_learn(0, 11));
        assert!(slot.learn(OwnDataSiteEntry::new(0, 11, 3, "x")));
        assert_eq!(slot.state(), IcStateKind::Monomorphic);
        assert!(slot.lookup(0, 0, "x").is_none());
        assert!(slot.lookup(0, 0, "").is_none());
        // Wrong owner / wrong key miss against the learned way too.
        assert!(slot.lookup(1, 11, "x").is_none());
        assert!(slot.lookup(0, 11, "").is_none());
        // Polymorphic scan: `lookup_poly` must not materialize a free way for
        // any key, including the empty key that a free way's zeroed fields
        // would otherwise "match".
        assert!(slot.learn(OwnDataSiteEntry::new(0, 12, 4, "x")));
        assert_eq!(slot.state(), IcStateKind::Polymorphic);
        for key in ["", "x", "\0", "anything"] {
            assert!(slot.lookup(0, 0, key).is_none());
        }
        assert_eq!(slot.lookup(0, 11, "x").map(|e| e.slot), Some(3));
        assert_eq!(slot.lookup(0, 12, "x").map(|e| e.slot), Some(4));
        // Invalidation frees every way again; nothing may answer.
        slot.invalidate_all();
        assert_eq!(slot.state(), IcStateKind::Uninitialized);
        assert!(slot.lookup(0, 11, "x").is_none());
        assert!(slot.lookup(0, 12, "x").is_none());
    }

    #[test]
    fn slot_is_compact() {
        // Budget: 4 ways x 24 B = 96, plus the exact-long-key box (16) and the
        // three state bytes (padded to 8) = 120 B. The +16 over the old 104 B
        // bound is the long-key EXACTNESS proof (see `exact_long_key`), not
        // slack, and it is paid once per site rather than once per way; the
        // sidecar therefore stays small enough that a warm site does not evict
        // the guest's own working set.
        assert!(std::mem::size_of::<OwnDataSiteEntry>() <= 24);
        assert!(std::mem::size_of::<InlineCacheSlot>() <= 120);

        // The measured win is the HOT SPAN, asserted as offsets so it cannot
        // rot: everything a monomorphic hit reads (`state`, the long-key
        // discriminant, and `ways[0]`'s owner/shape/len/hash) must live inside
        // the slot's first 64-byte cache line, i.e. the span from `state` to
        // the end of `ways[0]` is <= 64 B, so a hit touches at most two lines
        // and one whenever the slot base sits at line offset 0 or 16.
        // `#[repr(C)]` is what makes this true; under `repr(Rust)` rustc sorted
        // `ways` first and the state byte landed at offset 112, i.e. always in
        // a different line from `ways[0]`.
        let slot = InlineCacheSlot::new();
        let base = &slot as *const InlineCacheSlot as usize;
        let offset_of = |p: usize| p - base;
        let state_at = offset_of(&slot.state as *const IcStateKind as usize);
        let key_at = offset_of(&slot.exact_long_key as *const Option<Box<str>> as usize);
        let ways_at = offset_of(&slot.ways[0] as *const OwnDataSiteEntry as usize);
        assert_eq!(state_at, 0, "the state byte must be the first field");
        assert!(
            key_at + std::mem::size_of::<Option<Box<str>>>() <= 64,
            "the long-key discriminant left the hot cache line"
        );
        assert!(
            ways_at + std::mem::size_of::<OwnDataSiteEntry>() <= 64,
            "ways[0] left the state byte's cache line"
        );
        assert!(state_at < ways_at, "state must precede the ways array");
        // The whole slot still spans at most two 64-byte lines (120 B).
        assert!(std::mem::size_of::<InlineCacheSlot>() <= 2 * 64);
    }
}
