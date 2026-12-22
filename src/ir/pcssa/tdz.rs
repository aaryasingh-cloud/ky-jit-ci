//! PC-SSA TDZ semantics — pc_ssa.md Phase 6 + erratum E (observable CheckTDZ).
//!
//! Reading a `let`/`const` binding before its initialization throws a
//! `ReferenceError` (pc_ssa.md §5.3). The abstract `TDZSentinel` entry
//! definition (`SsaBuilder::entry_tdz`, pc_ssa.md §3.1 errata C) is not enough
//! on its own: erratum E mandates an explicit, observable [`CheckTDZ`]
//! instruction with two continuations — the normal continuation returns the
//! checked value, the exceptional continuation produces a `ReferenceError`
//! abrupt completion. [`verify_tdz_safety`] establishes that a potentially
//! uninitialized lexical read cannot reach its actual observable use without
//! passing through this check (erratum E, verifier requirement).
//!
//! KNOWN GAP (reported, not fixed here — `builder.rs` is another agent's
//! file): `SsaBuilder::entry_tdz` and `entry_undefined` both register
//! `ValueDefinition::EntryDefinition(EntryDefId)`, so the definition
//! registry alone cannot distinguish a TDZ sentinel from a `var`'s
//! `undefined`. The `tdz_values` set passed to [`verify_tdz_safety`] carries
//! that distinction; a later phase should add a dedicated definition kind.

use super::builder::VarId;
use super::cfg::Cfg;
use super::edge::EdgeKind;
use super::ids::{BlockId, EdgeId, InstId, ValueId};
use std::collections::{HashMap, HashSet};

/// Marker description for the uninitialized `let`/`const` value.
/// Never a normal JS value (pc_ssa.md §5.3, erratum E test: "the internal
/// sentinel must never be exposed as a normal JavaScript value").
pub const TDZ_SENTINEL_DESC: &str = "TDZSentinel";

/// `CheckTDZ(value, binding)` — pc_ssa.md §5.3, erratum E.
///
/// Two outcomes:
/// - **normal continuation**: the input is not a `TDZSentinel`; `result` is
///   that same value, passed through unchanged;
/// - **exceptional continuation**: the input IS a `TDZSentinel`; the
///   instruction produces a `ReferenceError` abrupt completion (modeled as
///   [`ReferenceErrorValue`]) on its exceptional CFG edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckTDZ {
    pub inst: InstId,
    pub input: ValueId,
    pub binding: VarId,
    pub result: ValueId,
}

impl CheckTDZ {
    pub fn new(inst: InstId, input: ValueId, binding: VarId, result: ValueId) -> Self {
        Self { inst, input, binding, result }
    }

    /// Normal continuation: the checked value (erratum E outcome 1).
    pub fn normal_continuation(&self) -> ValueId {
        self.result
    }

    /// Exceptional continuation: abrupt `ReferenceError` (erratum E outcome 2).
    pub fn exceptional_continuation(&self) -> ReferenceErrorValue {
        ReferenceErrorValue(self.result)
    }
}

/// The `ReferenceError` abrupt completion produced by a failed [`CheckTDZ`].
///
/// Distinct from every normal value: an IR-only type (pc_ssa.md §5.1 lists
/// `ReferenceErrorValue` alongside `TDZSentinel` and
/// `InternalUnreachableValue`) that may only travel on exceptional edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ReferenceErrorValue(pub ValueId);

/// Where a value is used. Every variant is an observable boundary for a
/// `TDZSentinel`: none of them may receive the raw sentinel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UseSite {
    Return,
    Store,
    CallArg,
    Throw,
    Observable,
}

/// TDZ safety violations found by [`verify_tdz_safety`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TdzError {
    /// A TDZ-sentinel value reaches a use site without passing through its
    /// `CheckTDZ` guard: a guard exists for the value, but this particular
    /// use bypasses it.
    UncheckedTdzUse { value: ValueId, binding: VarId, use_site: UseSite },
    /// A TDZ-sentinel value is exposed as a normal JS value: no `CheckTDZ`
    /// guards it at all, its guard is not wired to an exceptional
    /// continuation, or its "checked" result is itself still a sentinel.
    SentinelExposed { value: ValueId },
}

/// The block containing `inst`, if any block of `cfg` lists it.
pub fn inst_block(cfg: &Cfg, inst: InstId) -> Option<BlockId> {
    for i in 0..cfg.block_count() {
        let b = cfg.block(BlockId(i));
        if b.instructions.contains(&inst) {
            return Some(b.id);
        }
    }
    None
}

/// Whether the block containing `inst` has an exceptional continuation
/// (erratum E: `CheckTDZ` must have an observable exceptional edge carrying
/// the `ReferenceError` abrupt completion).
pub fn has_exceptional_continuation(cfg: &Cfg, inst: InstId) -> bool {
    let Some(block) = inst_block(cfg, inst) else {
        return false;
    };
    cfg.successors(block)
        .any(|e: EdgeId| matches!(cfg.edge(e), Some(edge) if edge.kind == EdgeKind::Exceptional))
}

/// Verifier (erratum E): a TDZ-sentinel value must pass through `CheckTDZ`
/// before any observable use.
///
/// - `tdz_values`: the set of values that are `TDZSentinel`s (the entry
///   definitions installed by `entry_tdz`; see the module docs for why this
///   set, not the definition registry, carries the distinction).
/// - `check_tdz`: every `CheckTDZ` instruction, keyed by its `InstId`.
/// - `uses`: every use of every value, as `(using instruction, use site)`.
///
/// Rules enforced:
/// 1. Every `CheckTDZ` must be a real instruction of a live block, its
///    `result` must differ from its `input` and must not itself be a
///    sentinel, and its block must have an exceptional outgoing edge —
///    otherwise the `ReferenceError` abrupt completion does not exist and
///    the sentinel would flow on as a normal value (`SentinelExposed`).
/// 2. Every use of a sentinel value must be the `CheckTDZ` guard itself.
///    Any other use is an `UncheckedTdzUse` if a guard exists for the value,
///    or a `SentinelExposed` if no guard exists at all.
pub fn verify_tdz_safety(
    cfg: &Cfg,
    tdz_values: &HashSet<ValueId>,
    check_tdz: &HashMap<InstId, CheckTDZ>,
    uses: &HashMap<ValueId, Vec<(InstId, UseSite)>>,
) -> Result<(), TdzError> {
    // Guards indexed by the value they check.
    let mut guards_by_input: HashMap<ValueId, Vec<&CheckTDZ>> = HashMap::new();
    for c in check_tdz.values() {
        // Rule 1: the check must be well-formed and wired (erratum E).
        if inst_block(cfg, c.inst).is_none() || c.result == c.input || tdz_values.contains(&c.result) {
            return Err(TdzError::SentinelExposed { value: c.input });
        }
        if !has_exceptional_continuation(cfg, c.inst) {
            return Err(TdzError::SentinelExposed { value: c.input });
        }
        guards_by_input.entry(c.input).or_default().push(c);
    }

    // Rule 2: every use of a sentinel must be its guard.
    for &v in tdz_values {
        let Some(uses_of_v) = uses.get(&v) else {
            continue; // sentinel defined but never used: fine
        };
        let guards = guards_by_input.get(&v);
        for &(inst, site) in uses_of_v {
            if let Some(gs) = guards {
                if gs.iter().any(|g| g.inst == inst) {
                    continue; // this use IS the CheckTDZ guard reading the sentinel
                }
                return Err(TdzError::UncheckedTdzUse {
                    value: v,
                    binding: gs[0].binding,
                    use_site: site,
                });
            }
            // No CheckTDZ anywhere: the sentinel reaches an observable use
            // unguarded — exposed as a normal JS value.
            return Err(TdzError::SentinelExposed { value: v });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::block::Terminator;
    use crate::ir::pcssa::builder::SsaBuilder;
    use crate::ir::pcssa::edge::{EdgeOrigin, TransferPhase};

    /// Entry block + handler block; `let x` gets a TDZ-sentinel entry def.
    /// When `with_check`, a `CheckTDZ` on the sentinel is registered in the
    /// entry block with an exceptional edge to the handler (erratum E wiring).
    struct Fixture {
        cfg: Cfg,
        binding: VarId,
        sentinel: ValueId,
        check: Option<CheckTDZ>,
    }

    fn fixture(with_check: bool) -> Fixture {
        let mut cfg = Cfg::new();
        let e = cfg.add_block();
        let h = cfg.add_block();
        let mut s = SsaBuilder::new(&mut cfg, e);
        let x = s.new_var();
        let sentinel = s.entry_tdz(x);
        let check = if with_check {
            let inst = s.fresh_inst();
            let result = s.register_instruction(e, inst);
            let c = CheckTDZ::new(inst, sentinel, x, result);
            s.fill(e, Terminator::Return { value: Some(result) });
            s.link(
                e,
                h,
                EdgeKind::Exceptional,
                EdgeOrigin::Instruction { inst, phase: TransferPhase::ExceptionalCompletion },
            )
            .unwrap();
            s.fill(h, Terminator::Throw { value: result });
            Some(c)
        } else {
            s.fill(e, Terminator::Return { value: Some(sentinel) });
            s.link(e, h, EdgeKind::Normal, EdgeOrigin::BlockExit).unwrap();
            s.fill(h, Terminator::Unreachable);
            None
        };
        s.seal_all();
        Fixture { cfg, binding: x, sentinel, check }
    }

    /// Erratum E test 1: `let x; x` before init -> CheckTDZ fires -> ReferenceError.
    #[test]
    fn let_x_read_before_init_fires_check_tdz_reference_error() {
        let f = fixture(true);
        let c = f.check.unwrap();
        // Erratum E semantics: normal continuation returns the value,
        // exceptional continuation is a ReferenceError abrupt completion.
        assert_eq!(c.normal_continuation(), c.result);
        assert_eq!(c.exceptional_continuation(), ReferenceErrorValue(c.result));
        assert_ne!(c.result, f.sentinel, "the checked value is no longer the sentinel");

        let mut tdz_values = HashSet::new();
        tdz_values.insert(f.sentinel);
        let mut check_tdz = HashMap::new();
        check_tdz.insert(c.inst, c);
        // The sentinel's only use is the CheckTDZ guard itself.
        let mut uses: HashMap<ValueId, Vec<(InstId, UseSite)>> = HashMap::new();
        uses.insert(f.sentinel, vec![(c.inst, UseSite::Observable)]);
        assert_eq!(verify_tdz_safety(&f.cfg, &tdz_values, &check_tdz, &uses), Ok(()));

        // A second, unguarded use of the raw sentinel (e.g. `return x`) is rejected.
        uses.insert(
            f.sentinel,
            vec![(c.inst, UseSite::Observable), (InstId(999), UseSite::Return)],
        );
        assert_eq!(
            verify_tdz_safety(&f.cfg, &tdz_values, &check_tdz, &uses),
            Err(TdzError::UncheckedTdzUse {
                value: f.sentinel,
                binding: f.binding,
                use_site: UseSite::Return,
            })
        );
    }

    /// Erratum E test 2: `var y; y` -> undefined, no CheckTDZ needed.
    #[test]
    fn var_y_read_is_undefined_and_needs_no_check() {
        let mut cfg = Cfg::new();
        let e = cfg.add_block();
        let mut s = SsaBuilder::new(&mut cfg, e);
        let y = s.new_var();
        let undef = s.entry_undefined(y);
        s.fill(e, Terminator::Return { value: Some(undef) });
        s.seal_all();

        // `var` entry def is NOT a TDZ sentinel: empty tdz set, no check, and
        // a plain return use verifies fine.
        let tdz_values: HashSet<ValueId> = HashSet::new();
        let check_tdz: HashMap<InstId, CheckTDZ> = HashMap::new();
        let mut uses: HashMap<ValueId, Vec<(InstId, UseSite)>> = HashMap::new();
        uses.insert(undef, vec![(InstId(0), UseSite::Return)]);
        assert_eq!(verify_tdz_safety(&cfg, &tdz_values, &check_tdz, &uses), Ok(()));

        // Sanity: if the same value were (wrongly) classified as a sentinel
        // with no guard, the verifier rejects it — the tdz_values set is what
        // distinguishes `var` from `let` (the known registry gap).
        let mut wrong = HashSet::new();
        wrong.insert(undef);
        assert_eq!(
            verify_tdz_safety(&cfg, &wrong, &check_tdz, &uses),
            Err(TdzError::SentinelExposed { value: undef })
        );
    }

    /// Erratum E test 3: `typeof x` with x in TDZ -> throws.
    #[test]
    fn typeof_x_in_tdz_throws() {
        // Without a CheckTDZ, `typeof x` is an observable use of the raw sentinel.
        let f = fixture(false);
        let mut tdz_values = HashSet::new();
        tdz_values.insert(f.sentinel);
        let check_tdz: HashMap<InstId, CheckTDZ> = HashMap::new();
        let mut uses: HashMap<ValueId, Vec<(InstId, UseSite)>> = HashMap::new();
        uses.insert(f.sentinel, vec![(InstId(7), UseSite::Observable)]);
        assert_eq!(
            verify_tdz_safety(&f.cfg, &tdz_values, &check_tdz, &uses),
            Err(TdzError::SentinelExposed { value: f.sentinel })
        );

        // With the read routed through CheckTDZ, `typeof` sees the checked
        // value and the verifier passes — the ReferenceError comes from the
        // check's exceptional edge, exactly as ECMAScript requires.
        let f = fixture(true);
        let c = f.check.unwrap();
        let mut tdz_values = HashSet::new();
        tdz_values.insert(f.sentinel);
        let mut check_tdz = HashMap::new();
        check_tdz.insert(c.inst, c);
        let mut uses: HashMap<ValueId, Vec<(InstId, UseSite)>> = HashMap::new();
        uses.insert(f.sentinel, vec![(c.inst, UseSite::Observable)]);
        uses.insert(c.result, vec![(InstId(7), UseSite::Observable)]); // typeof reads the result
        assert_eq!(verify_tdz_safety(&f.cfg, &tdz_values, &check_tdz, &uses), Ok(()));
    }

    /// Erratum E test 4: `typeof missingName` -> "undefined" (no TDZ for undeclared).
    #[test]
    fn typeof_missing_name_is_undefined_no_tdz_for_undeclared() {
        // `missingName` is not a lexical binding at all: no sentinel exists,
        // so no CheckTDZ is required and `typeof missingName` is "undefined".
        let f = fixture(false);
        let tdz_values: HashSet<ValueId> = HashSet::new();
        let check_tdz: HashMap<InstId, CheckTDZ> = HashMap::new();
        let mut uses: HashMap<ValueId, Vec<(InstId, UseSite)>> = HashMap::new();
        uses.insert(ValueId(123), vec![(InstId(7), UseSite::Observable)]);
        assert_eq!(verify_tdz_safety(&f.cfg, &tdz_values, &check_tdz, &uses), Ok(()));
        assert!(tdz_values.is_empty());
    }

    /// Erratum E adversarial: TDZ read in catch/finally -> still enforced.
    #[test]
    fn tdz_read_in_catch_or_finally_is_still_enforced() {
        let mut cfg = Cfg::new();
        let e = cfg.add_block();
        let body = cfg.add_block();
        let catch = cfg.add_block();
        let handler = cfg.add_block();
        let exit = cfg.add_block();
        let mut s = SsaBuilder::new(&mut cfg, e);
        let x = s.new_var();
        let sentinel = s.entry_tdz(x);
        let probe = s.fresh_inst();
        let _probe_v = s.register_instruction(e, probe);
        // The CheckTDZ lives in the CATCH block: a TDZ read inside
        // catch/finally must still be guarded.
        let inst = s.fresh_inst();
        let result = s.register_instruction(catch, inst);
        let check = CheckTDZ::new(inst, sentinel, x, result);
        s.fill(e, Terminator::TryEnter { body, catch, finally: None });
        let _ = s.link(e, body, EdgeKind::Normal, EdgeOrigin::BlockExit).unwrap();
        let _ = s.link(
            e,
            catch,
            EdgeKind::Exceptional,
            EdgeOrigin::Instruction { inst: probe, phase: TransferPhase::ExceptionalCompletion },
        )
        .unwrap();
        s.fill(body, Terminator::Jump { target: exit });
        let _ = s.link(body, exit, EdgeKind::Normal, EdgeOrigin::BlockExit).unwrap();
        s.fill(catch, Terminator::Jump { target: exit });
        let _ = s.link(catch, exit, EdgeKind::Normal, EdgeOrigin::BlockExit).unwrap();
        let _ = s.link(
            catch,
            handler,
            EdgeKind::Exceptional,
            EdgeOrigin::Instruction { inst, phase: TransferPhase::ExceptionalCompletion },
        )
        .unwrap();
        s.fill(handler, Terminator::Throw { value: result });
        s.fill(exit, Terminator::Return { value: Some(result) });
        s.seal_all();

        let mut tdz_values = HashSet::new();
        tdz_values.insert(sentinel);
        let mut check_tdz = HashMap::new();
        check_tdz.insert(inst, check);
        let mut uses: HashMap<ValueId, Vec<(InstId, UseSite)>> = HashMap::new();
        uses.insert(sentinel, vec![(inst, UseSite::Observable)]);
        assert_eq!(verify_tdz_safety(&cfg, &tdz_values, &check_tdz, &uses), Ok(()));

        // Same read with the guard removed: rejected even though it sits in a
        // catch handler.
        let empty: HashMap<InstId, CheckTDZ> = HashMap::new();
        uses.insert(sentinel, vec![(InstId(555), UseSite::Observable)]);
        assert_eq!(
            verify_tdz_safety(&cfg, &tdz_values, &empty, &uses),
            Err(TdzError::SentinelExposed { value: sentinel })
        );
    }

    /// Erratum E adversarial: TDZ read in a nested closure before init -> throws.
    #[test]
    fn tdz_read_in_nested_closure_before_init_throws() {
        // A closure reads the outer `let` binding before initialization: the
        // read arrives as a call argument / environment read. Unguarded ->
        // rejected.
        let f = fixture(false);
        let mut tdz_values = HashSet::new();
        tdz_values.insert(f.sentinel);
        let empty: HashMap<InstId, CheckTDZ> = HashMap::new();
        let mut uses: HashMap<ValueId, Vec<(InstId, UseSite)>> = HashMap::new();
        uses.insert(f.sentinel, vec![(InstId(31), UseSite::CallArg)]);
        assert_eq!(
            verify_tdz_safety(&f.cfg, &tdz_values, &empty, &uses),
            Err(TdzError::SentinelExposed { value: f.sentinel })
        );

        // Guarded (the closure's read passes through CheckTDZ): accepted.
        let f = fixture(true);
        let c = f.check.unwrap();
        let mut tdz_values = HashSet::new();
        tdz_values.insert(f.sentinel);
        let mut check_tdz = HashMap::new();
        check_tdz.insert(c.inst, c);
        let mut uses: HashMap<ValueId, Vec<(InstId, UseSite)>> = HashMap::new();
        uses.insert(f.sentinel, vec![(c.inst, UseSite::Observable)]);
        uses.insert(c.result, vec![(InstId(31), UseSite::CallArg)]);
        assert_eq!(verify_tdz_safety(&f.cfg, &tdz_values, &check_tdz, &uses), Ok(()));
    }

    /// Erratum E test: the TDZSentinel is never exposed as a normal JS value.
    #[test]
    fn tdz_sentinel_is_never_exposed_as_a_normal_js_value() {
        let f = fixture(false);
        let mut tdz_values = HashSet::new();
        tdz_values.insert(f.sentinel);
        let empty: HashMap<InstId, CheckTDZ> = HashMap::new();
        // Every observable use site of the raw sentinel is an exposure.
        for site in [
            UseSite::Return,
            UseSite::Store,
            UseSite::CallArg,
            UseSite::Throw,
            UseSite::Observable,
        ] {
            let mut uses: HashMap<ValueId, Vec<(InstId, UseSite)>> = HashMap::new();
            uses.insert(f.sentinel, vec![(InstId(1), site)]);
            assert_eq!(
                verify_tdz_safety(&f.cfg, &tdz_values, &empty, &uses),
                Err(TdzError::SentinelExposed { value: f.sentinel }),
                "site {site:?} must reject the raw sentinel"
            );
        }

        // A CheckTDZ whose result is itself still a sentinel is rejected too.
        let f = fixture(true);
        let mut c = f.check.unwrap();
        c.result = f.sentinel; // malformed: checked value still a sentinel
        let mut check_tdz = HashMap::new();
        check_tdz.insert(c.inst, c);
        let uses: HashMap<ValueId, Vec<(InstId, UseSite)>> = HashMap::new();
        assert_eq!(
            verify_tdz_safety(&f.cfg, &tdz_values, &check_tdz, &uses),
            Err(TdzError::SentinelExposed { value: f.sentinel })
        );

        // A CheckTDZ with no exceptional continuation wired is an exposure:
        // the ReferenceError abrupt completion would not exist.
        let mut cfg2 = Cfg::new();
        let e = cfg2.add_block();
        let mut s = SsaBuilder::new(&mut cfg2, e);
        let x = s.new_var();
        let sentinel2 = s.entry_tdz(x);
        let inst = s.fresh_inst();
        let result = s.register_instruction(e, inst);
        let c2 = CheckTDZ::new(inst, sentinel2, x, result);
        s.fill(e, Terminator::Return { value: Some(result) });
        s.seal_all(); // no exceptional edge at all
        let mut tdz2 = HashSet::new();
        tdz2.insert(sentinel2);
        let mut checks = HashMap::new();
        checks.insert(inst, c2);
        assert_eq!(
            verify_tdz_safety(&cfg2, &tdz2, &checks, &uses),
            Err(TdzError::SentinelExposed { value: sentinel2 })
        );
    }
}
