//! PC-SSA Braun sealed-block SSA construction — Phase A2 (pc_ssa.md Document 1 §3).
//!
//! Implements the core of Braun et al. 2013 ("Simple and Efficient Construction
//! of Static Single Assignment Form") adapted to the PC-SSA representation:
//!
//! - `write_variable` / `read_variable` / `read_variable_recursive` / `seal_block`
//!   / `try_remove_trivial_phi` (pc_ssa.md §3.2)
//! - φ operands keyed by stable `EdgeId`, one per incoming edge (pc_ssa.md §1.3,
//!   §2.2, erratum G: per-φ coverage, not per-join placement) — A2.4
//! - entry-definition policy: `var` → `undefined`, `let`/`const` → `TDZSentinel`,
//!   parameters → the parameter value (pc_ssa.md §3.1, errata C) — A2.2
//! - every `ValueId` gets exactly one registered `ValueDefinition` (CORRECTION C)
//! - the five construction invariants of pc_ssa.md §3.3 are enforced with
//!   `debug_assert!` (panic in debug builds only)
//! - loop headers stay unsealed until their backedge is added (invariant 4,
//!   A2.5): `Cfg::add_edge` rejects edges to sealed blocks (CORRECTION B), so
//!   the driver simply adds every edge first and seals afterwards; `seal_all`
//!   is the safe convenience for that order.
//!
//! REPORTED API gaps (not edited — the A1 files are owned by another agent):
//! 1. `Cfg` owns blocks and edges but has no φ storage; this builder owns the
//!    `Phi` objects in `phis: HashMap<PhiId, Phi>` during construction and only
//!    pushes `PhiId`s into `Block::phi_list`. A later phase (verifier/Phase 3)
//!    needs a permanent home for them (e.g. a φ arena on `Cfg`).
//! 2. `ValueDefinition` (value.rs) has no `Phi(PhiId)` variant; φ results are
//!    registered as `InternalDefinition` here. Recommend adding a `Phi` variant.
//! 3. `Cfg::add_edge` enforces invariant 2 (no predecessors onto a sealed block)
//!    but not invariant 1 (source must be filled); `SsaBuilder::link` enforces
//!    invariant 1 with a debug assert.

use std::collections::HashMap;

use super::block::{Block, Phi, PhiState, Terminator};
use super::cfg::{Cfg, CfgError};
use super::edge::{EdgeKind, EdgeOrigin};
use super::ids::{BlockId, EdgeId, EntryDefId, InstId, InternalDefId, ParamId, PhiId, ValueId};
use super::value::ValueDefinition;

/// Source-language variable ID (pc_ssa.md §3.1: `currentDef` is keyed by
/// variable ID and block ID).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VarId(pub u32);

/// Braun sealed-block SSA builder over a [`Cfg`].
///
/// Owns all SSA construction state: the per-(var, block) reaching definitions,
/// the incomplete φs being constructed, the φ objects themselves, the
/// `ValueDefinition` registry (CORRECTION C) and the trivial-φ replacement map.
pub struct SsaBuilder<'a> {
    cfg: &'a mut Cfg,
    /// Entry block: entry definitions are installed as `current_def[(var, entry)]`.
    entry: BlockId,
    /// `currentDef`: map from (variable, block) to the current reaching definition.
    current_def: HashMap<(VarId, BlockId), ValueId>,
    /// `incompletePhis`: map from block to the φs being constructed for it
    /// (invariant 3: each entry is associated with the specific (var, block)).
    incomplete_phis: HashMap<BlockId, Vec<(VarId, PhiId)>>,
    /// CORRECTION C registry: every `ValueId` has exactly one definition.
    value_defs: HashMap<ValueId, ValueDefinition>,
    /// φ objects (REPORTED gap 1: `Cfg` has no φ storage, the builder owns them).
    phis: HashMap<PhiId, Phi>,
    /// Trivial-φ replacements: removed φ result → canonical replacement
    /// (errata D: resolve to canonical values, no replacement chains).
    replacements: HashMap<ValueId, ValueId>,
    /// (var, block) entries removed from `current_def` by errata D's
    /// conditional update; kept so a later read does not recreate the φ.
    resolved: HashMap<(VarId, BlockId), ValueId>,
    next_var: u32,
    next_value: u32,
    next_inst: u32,
    next_phi: u32,
    next_entry_def: u32,
    next_internal: u32,
}

impl<'a> SsaBuilder<'a> {
    /// A new builder over `cfg`; `entry` is the function entry block where
    /// entry definitions are installed.
    pub fn new(cfg: &'a mut Cfg, entry: BlockId) -> Self {
        Self {
            cfg,
            entry,
            current_def: HashMap::new(),
            incomplete_phis: HashMap::new(),
            value_defs: HashMap::new(),
            phis: HashMap::new(),
            replacements: HashMap::new(),
            resolved: HashMap::new(),
            next_var: 0,
            next_value: 0,
            next_inst: 0,
            next_phi: 0,
            next_entry_def: 0,
            next_internal: 0,
        }
    }

    // ------------------------------------------------------------------
    // ID allocation and definition registration
    // ------------------------------------------------------------------

    pub fn new_var(&mut self) -> VarId {
        let v = VarId(self.next_var);
        self.next_var += 1;
        v
    }

    pub fn fresh_value(&mut self) -> ValueId {
        let v = ValueId(self.next_value);
        self.next_value += 1;
        v
    }

    pub fn fresh_inst(&mut self) -> InstId {
        let i = InstId(self.next_inst);
        self.next_inst += 1;
        i
    }

    pub fn fresh_phi(&mut self) -> PhiId {
        let p = PhiId(self.next_phi);
        self.next_phi += 1;
        p
    }

    /// Register an ordinary instruction result in block `block`
    /// (CORRECTION C: `ValueDefinition::Instruction`) and return its `ValueId`.
    pub fn register_instruction(&mut self, block: BlockId, inst: InstId) -> ValueId {
        let v = self.fresh_value();
        debug_assert!(
            self.value_defs.insert(v, ValueDefinition::Instruction(inst)).is_none(),
            "CORRECTION C: duplicate definition for {v:?}"
        );
        self.cfg.block_mut(block).instructions.push(inst);
        v
    }

    // ------------------------------------------------------------------
    // A2.2 — entry-definition policy (pc_ssa.md §3.1, errata C)
    // ------------------------------------------------------------------

    /// Install `value` as the entry definition of `var` at the entry block,
    /// registering its definition kind (CORRECTION C).
    ///
    /// Policy: `var` → JS `undefined`, `let`/`const` → `TDZSentinel`,
    /// parameters → the parameter value itself.
    pub fn set_entry_def(&mut self, var: VarId, value: ValueId, def: ValueDefinition) {
        debug_assert!(
            self.value_defs.insert(value, def).is_none(),
            "CORRECTION C: duplicate definition for {value:?}"
        );
        self.current_def.insert((var, self.entry), value);
    }

    /// Entry definition for a parameter: the parameter value itself.
    pub fn entry_param(&mut self, var: VarId, param: ParamId) -> ValueId {
        let v = self.fresh_value();
        self.set_entry_def(var, v, ValueDefinition::Parameter(param));
        v
    }

    /// Entry definition for a `var` binding: the JS `undefined` constant.
    pub fn entry_undefined(&mut self, var: VarId) -> ValueId {
        let v = self.fresh_value();
        let id = EntryDefId(self.next_entry_def);
        self.next_entry_def += 1;
        self.set_entry_def(var, v, ValueDefinition::EntryDefinition(id));
        v
    }

    /// Entry definition for a `let`/`const` binding: the `TDZSentinel`
    /// (never the JS value `undefined`; pc_ssa.md §3.2, errata C).
    pub fn entry_tdz(&mut self, var: VarId) -> ValueId {
        let v = self.fresh_value();
        let id = EntryDefId(self.next_entry_def);
        self.next_entry_def += 1;
        self.set_entry_def(var, v, ValueDefinition::EntryDefinition(id));
        v
    }

    // ------------------------------------------------------------------
    // CFG driving helpers (invariants 1 and 2)
    // ------------------------------------------------------------------

    pub fn cfg(&self) -> &Cfg {
        &*self.cfg
    }

    pub fn entry(&self) -> BlockId {
        self.entry
    }

    pub fn add_block(&mut self) -> BlockId {
        self.cfg.add_block()
    }

    /// Set the block's terminator; setting it also fills the block
    /// (invariant 1: a block cannot receive a successor until filled).
    pub fn fill(&mut self, block: BlockId, terminator: Terminator) {
        self.cfg.block_mut(block).set_terminator(terminator);
    }

    /// Add an edge from `source` to `target`.
    ///
    /// Invariant 1 is enforced here: `source` must be filled (its terminator
    /// set) before it can receive a successor. Invariant 2 is enforced by
    /// `Cfg::add_edge` itself (CORRECTION B: `Err(EdgeToSealedBlock)` when the
    /// target is sealed).
    pub fn link(
        &mut self,
        source: BlockId,
        target: BlockId,
        kind: EdgeKind,
        origin: EdgeOrigin,
    ) -> Result<EdgeId, CfgError> {
        debug_assert!(
            self.cfg.block(source).filled,
            "invariant 1: block {source:?} cannot receive a successor until filled"
        );
        self.cfg.add_edge(source, target, kind, origin)
    }

    /// Seal every block. Safe only after all edges have been added —
    /// `Cfg::add_edge` rejects edges to sealed blocks, so sealing order cannot
    /// strand a predecessor (A2.5: add loop backedges BEFORE calling this).
    pub fn seal_all(&mut self) {
        let n = self.cfg.block_count();
        for i in 0..n {
            let _ = self.seal_block(BlockId(i));
        }
    }

    // ------------------------------------------------------------------
    // A2.3 — core algorithms (Braun et al. 2013)
    // ------------------------------------------------------------------

    /// `writeVariable` (Braun Alg. 1).
    ///
    /// Sealed block: the predecessor set is final, so the write is a plain
    /// reaching definition — `current_def[(var, block)] = value` (this is also
    /// the repair API of erratum B for a sealed block).
    ///
    /// Unsealed block: the write replaces the reaching definition *inside* the
    /// block. Any incomplete φ for `(var, block)` (created by an earlier read in
    /// this block) is preserved — it merges the entry values and is completed
    /// by `seal_block`; invariant 3 keeps it associated with exactly this
    /// `(var, block)`. (Braun Alg. 1 is an unconditional `currentDef`
    /// assignment; the branch here only makes the incomplete-φ retention
    /// explicit — see the A2 report for the task-wording ambiguity.)
    pub fn write_variable(&mut self, var: VarId, block: BlockId, value: ValueId) {
        debug_assert!(
            self.value_defs.contains_key(&value),
            "write_variable: {value:?} has no registered definition (CORRECTION C)"
        );
        if self.cfg.is_sealed(block) {
            self.current_def.insert((var, block), value);
        } else {
            if let Some(incs) = self.incomplete_phis.get(&block) {
                for (_, p) in incs {
                    debug_assert_eq!(
                        self.phis.get(p).map(|ph| ph.block),
                        Some(block),
                        "invariant 3: incomplete φ must be associated with its (var, block)"
                    );
                }
            }
            self.current_def.insert((var, block), value);
        }
    }

    /// `readVariable` (Braun Alg. 2): the current reaching definition if there
    /// is one, otherwise `read_variable_recursive`.
    pub fn read_variable(&mut self, var: VarId, block: BlockId) -> ValueId {
        if let Some(&v) = self.current_def.get(&(var, block)) {
            return self.canonical(v);
        }
        if let Some(&v) = self.resolved.get(&(var, block)) {
            return v;
        }
        self.read_variable_recursive(var, block)
    }

    /// `readVariableRecursive` (Braun Alg. 3), with φ operands keyed by
    /// `EdgeId` (A2.4).
    ///
    /// - Unsealed block: create an *incomplete* φ and register it in
    ///   `current_def` BEFORE any recursive read can revisit the block
    ///   (invariant 5, cycle breaking).
    /// - Sealed block: create a complete φ, fill one operand per incoming
    ///   `EdgeId` (`cfg.predecessors(block)` → `cfg.edge(e).source`), then
    ///   `try_remove_trivial_phi`. The φ is also registered in `current_def`
    ///   before recursing into predecessors so a backedge that revisits this
    ///   block terminates (invariant 5).
    pub fn read_variable_recursive(&mut self, var: VarId, block: BlockId) -> ValueId {
        // Known reaching definition — also the cycle break when a recursive
        // read revisits this block (invariant 5).
        if let Some(&v) = self.current_def.get(&(var, block)) {
            return self.canonical(v);
        }
        if let Some(&v) = self.resolved.get(&(var, block)) {
            return v;
        }
        if !self.cfg.is_sealed(block) {
            let value = self.fresh_value();
            let phi_id = self.fresh_phi();
            let mut phi = Phi::new(phi_id, value, block);
            phi.state = PhiState::Incomplete;
            self.register_phi_result(value);
            self.phis.insert(phi_id, phi);
            self.cfg.block_mut(block).phi_list.push(phi_id);
            self.incomplete_phis.entry(block).or_default().push((var, phi_id));
            // Invariant 5: register in current_def BEFORE any recursion.
            self.current_def.insert((var, block), value);
            debug_assert_eq!(
                self.current_def.get(&(var, block)),
                Some(&value),
                "invariant 5: φ registered in current_def before recursive reads"
            );
            value
        } else {
            let value = self.fresh_value();
            let phi_id = self.fresh_phi();
            let mut phi = Phi::new(phi_id, value, block);
            phi.state = PhiState::Created;
            self.register_phi_result(value);
            self.phis.insert(phi_id, phi);
            self.cfg.block_mut(block).phi_list.push(phi_id);
            // Register before recursing into predecessors (self-loop backedges).
            self.current_def.insert((var, block), value);
            debug_assert_eq!(
                self.current_def.get(&(var, block)),
                Some(&value),
                "invariant 5: φ registered in current_def before recursive reads"
            );
            // A2.4: one operand per incoming EdgeId.
            let preds: Vec<(EdgeId, BlockId)> = self
                .cfg
                .predecessors(block)
                .filter_map(|e| self.cfg.edge(e).map(|ed| (e, ed.source)))
                .collect();
            for (e, src) in preds {
                let operand = self.read_variable_recursive(var, src);
                if let Some(p) = self.phis.get_mut(&phi_id) {
                    p.add_operand(e, operand);
                }
            }
            if let Some(p) = self.phis.get_mut(&phi_id) {
                p.state = PhiState::Completed;
            }
            self.try_remove_trivial_phi(var, block, phi_id);
            self.canonical(value)
        }
    }

    /// `sealBlock` (Braun Alg. 4).
    ///
    /// Invariant 2: the caller guarantees no further predecessors will be added
    /// to `block` (A2.5: loop headers must stay unsealed until their backedge
    /// is added — add all edges first, then seal). The block is marked sealed
    /// FIRST, which both enforces invariant 2 at the CFG level (`Cfg::add_edge`
    /// rejects sealed targets) and breaks recursion cycles through backedges
    /// (header → body → header). Then unsealed predecessors are sealed
    /// recursively, and finally this block's incomplete φs are completed —
    /// one operand per incoming `EdgeId` — and simplified.
    pub fn seal_block(&mut self, block: BlockId) -> Result<(), CfgError> {
        if self.cfg.is_sealed(block) {
            return Ok(());
        }
        self.cfg.seal_block(block)?;
        // Recursively seal unsealed predecessors (skip a self-loop: we just
        // sealed this block ourselves).
        let preds: Vec<(EdgeId, BlockId)> = self
            .cfg
            .predecessors(block)
            .filter_map(|e| self.cfg.edge(e).map(|ed| (e, ed.source)))
            .collect();
        for (_, src) in &preds {
            if *src != block && !self.cfg.is_sealed(*src) {
                self.seal_block(*src)?;
            }
        }
        // Complete this block's incomplete φs.
        let incomplete = self.incomplete_phis.remove(&block).unwrap_or_default();
        for (var, phi_id) in incomplete {
            if let Some(p) = self.phis.get(&phi_id) {
                debug_assert_eq!(p.block, block, "invariant 3: incomplete φ belongs to this block");
                debug_assert_eq!(p.state, PhiState::Incomplete);
            }
            let preds: Vec<(EdgeId, BlockId)> = self
                .cfg
                .predecessors(block)
                .filter_map(|e| self.cfg.edge(e).map(|ed| (e, ed.source)))
                .collect();
            for (e, src) in preds {
                let operand = self.read_variable_recursive(var, src);
                if let Some(p) = self.phis.get_mut(&phi_id) {
                    p.add_operand(e, operand);
                }
            }
            if let Some(p) = self.phis.get_mut(&phi_id) {
                p.state = PhiState::Completed;
            }
            self.try_remove_trivial_phi(var, block, phi_id);
        }
        Ok(())
    }

    /// `tryRemoveTrivialPhi` (Braun Alg. 5, errata D).
    ///
    /// A completed φ with exactly one distinct non-self operand is trivial:
    /// it is replaced by that operand (recorded in `replacements`, resolved to
    /// canonical values — no chains), all stored φ operands are canonicalized,
    /// and errata D's conditional `current_def` update is applied:
    /// `if current_def[(var, block)] == φ.result { remove it }` (the resolved
    /// value is kept in `resolved` so a later read does not recreate the φ).
    ///
    /// A φ with no operands or only self-references occurs only in unreachable
    /// control flow; it is replaced by a fresh `InternalUnreachableValue`
    /// (pc_ssa.md §3.2 — never the JS value `undefined`). Incomplete φs are
    /// never simplified (errata D).
    pub fn try_remove_trivial_phi(&mut self, var: VarId, block: BlockId, phi_id: PhiId) {
        let Some(phi) = self.phis.get(&phi_id) else {
            return;
        };
        if phi.state == PhiState::Incomplete {
            return; // errata D: do not simplify incomplete φ-nodes
        }
        let result = phi.result;
        let ops: Vec<ValueId> = phi.operands.values().copied().collect();
        let mut distinct: Vec<ValueId> = Vec::new();
        for op in ops {
            let c = self.canonical(op);
            if c == result {
                continue; // self-reference: only in unreachable cycles
            }
            if !distinct.contains(&c) {
                distinct.push(c);
            }
        }
        let replacement: Option<ValueId> = if distinct.len() == 1 {
            Some(distinct[0])
        } else if distinct.is_empty() {
            // Unreachable control flow: InternalUnreachableValue (pc_ssa.md §3.2).
            let v = self.fresh_value();
            let id = InternalDefId(self.next_internal);
            self.next_internal += 1;
            debug_assert!(self.value_defs.insert(v, ValueDefinition::InternalDefinition(id)).is_none());
            Some(v)
        } else {
            None
        };
        match replacement {
            Some(v) => {
                let v = self.canonical(v);
                self.replacements.insert(result, v);
                if let Some(p) = self.phis.get_mut(&phi_id) {
                    p.state = PhiState::Trivial;
                }
                // Canonicalize every stored φ operand (errata D: no replacement chains).
                for phi in self.phis.values_mut() {
                    for val in phi.operands.values_mut() {
                        *val = Self::resolve(&self.replacements, *val);
                    }
                }
                // errata D conditional current_def update.
                if self.current_def.get(&(var, block)) == Some(&result) {
                    self.current_def.remove(&(var, block));
                    self.resolved.insert((var, block), v);
                }
            }
            None => {
                if let Some(p) = self.phis.get_mut(&phi_id) {
                    p.state = PhiState::NonTrivial;
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Replacement resolution and inspection
    // ------------------------------------------------------------------

    /// Resolve a value through the trivial-φ replacement map to its canonical
    /// value (errata D: no arbitrary replacement chains).
    pub fn canonical(&self, v: ValueId) -> ValueId {
        Self::resolve(&self.replacements, v)
    }

    fn resolve(repl: &HashMap<ValueId, ValueId>, mut v: ValueId) -> ValueId {
        let mut steps = 0usize;
        while let Some(&n) = repl.get(&v) {
            v = n;
            steps += 1;
            debug_assert!(steps <= repl.len() + 1, "replacement chain cycle");
        }
        v
    }

    /// Register a φ result as an internal (non-instruction) definition.
    /// REPORTED gap 2: `ValueDefinition` has no `Phi(PhiId)` variant, so φ
    /// results use `InternalDefinition` here.
    fn register_phi_result(&mut self, value: ValueId) {
        let id = InternalDefId(self.next_internal);
        self.next_internal += 1;
        debug_assert!(self.value_defs.insert(value, ValueDefinition::InternalDefinition(id)).is_none());
    }

    pub fn phi(&self, id: PhiId) -> Option<&Phi> {
        self.phis.get(&id)
    }

    pub fn phis(&self) -> &HashMap<PhiId, Phi> {
        &self.phis
    }

    pub fn block(&self, id: BlockId) -> &Block {
        self.cfg.block(id)
    }

    pub fn value_def(&self, v: ValueId) -> Option<ValueDefinition> {
        self.value_defs.get(&v).copied()
    }

    /// The whole CORRECTION-C registry: every `ValueId` this builder ever
    /// allocated → its single definition kind.
    ///
    /// `value_def` answers per value, but a consumer that must publish the
    /// registry (e.g. building a `PcssaFunctionView`) cannot enumerate values
    /// without it: `next_value` is private and trivial-φ replacement invents
    /// fresh `InternalDefinition` values that no caller ever observed.
    pub fn value_defs(&self) -> &HashMap<ValueId, ValueDefinition> {
        &self.value_defs
    }

    pub fn current_def_of(&self, var: VarId, block: BlockId) -> Option<ValueId> {
        self.current_def.get(&(var, block)).copied()
    }

    pub fn incomplete_phis_of(&self, block: BlockId) -> &[(VarId, PhiId)] {
        match self.incomplete_phis.get(&block) {
            Some(v) => v.as_slice(),
            None => &[],
        }
    }

    pub fn is_sealed(&self, block: BlockId) -> bool {
        self.cfg.is_sealed(block)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn normal() -> (EdgeKind, EdgeOrigin) {
        (EdgeKind::Normal, EdgeOrigin::BlockExit)
    }

    fn nontrivial_phis(s: &SsaBuilder) -> Vec<PhiId> {
        s.phis()
            .iter()
            .filter(|(_, p)| p.state == PhiState::NonTrivial)
            .map(|(&id, _)| id)
            .collect()
    }

    /// Straight-line code: one write in the entry block, one read in the
    /// successor. The single-predecessor φ is created and removed as trivial,
    /// so no NonTrivial φ remains and the read resolves to the written value.
    #[test]
    fn straight_line_code_has_no_nontrivial_phis() {
        let mut cfg = Cfg::new();
        let e = cfg.add_block();
        let b = cfg.add_block();
        let mut s = SsaBuilder::new(&mut cfg, e);
        let x = s.new_var();
        let v0 = s.entry_undefined(x);
        let i0 = s.fresh_inst();
        let v1 = s.register_instruction(e, i0);
        s.write_variable(x, e, v1);
        s.fill(e, Terminator::Jump { target: b });
        let edge = s.link(e, b, normal().0, normal().1).unwrap();
        s.fill(b, Terminator::Return { value: None });
        s.seal_all();

        let got = s.read_variable(x, b);
        assert_eq!(got, v1, "single-pred read resolves to the reaching def");
        assert!(nontrivial_phis(&s).is_empty(), "straight-line code: no φ survives");
        // The φ created in B was trivial: one operand keyed by the EdgeId.
        let b_phis = s.block(b).phi_list.clone();
        assert_eq!(b_phis.len(), 1);
        let phi = s.phi(b_phis[0]).unwrap();
        assert_eq!(phi.state, PhiState::Trivial);
        assert_eq!(phi.operands.len(), 1);
        assert_eq!(phi.operands[&edge], v1);
        // CORRECTION C registry.
        assert_eq!(s.value_def(v1), Some(ValueDefinition::Instruction(i0)));
        assert!(matches!(s.value_def(v0), Some(ValueDefinition::EntryDefinition(_))));
    }

    /// if/else: the join block gets exactly one NonTrivial φ with two
    /// EdgeId-keyed operands (A2.4); the branch blocks get none.
    #[test]
    fn if_else_join_phi_has_two_edge_keyed_operands() {
        let mut cfg = Cfg::new();
        let e = cfg.add_block();
        let t = cfg.add_block();
        let f = cfg.add_block();
        let j = cfg.add_block();
        let mut s = SsaBuilder::new(&mut cfg, e);
        let x = s.new_var();
        let _entry = s.entry_undefined(x);

        let cond_i = s.fresh_inst();
        let cond = s.register_instruction(e, cond_i);
        s.fill(e, Terminator::CondBranch { cond, then: t, r#else: f });
        let _e_t = s.link(e, t, normal().0, normal().1).unwrap();
        let _e_f = s.link(e, f, normal().0, normal().1).unwrap();

        let i1 = s.fresh_inst();
        let v1 = s.register_instruction(t, i1);
        s.write_variable(x, t, v1);
        s.fill(t, Terminator::Jump { target: j });
        let t_j = s.link(t, j, normal().0, normal().1).unwrap();

        let i2 = s.fresh_inst();
        let v2 = s.register_instruction(f, i2);
        s.write_variable(x, f, v2);
        s.fill(f, Terminator::Jump { target: j });
        let f_j = s.link(f, j, normal().0, normal().1).unwrap();

        s.fill(j, Terminator::Return { value: None });
        s.seal_all();

        let got = s.read_variable(x, j);
        let j_phis = s.block(j).phi_list.clone();
        assert_eq!(j_phis.len(), 1, "exactly one φ at the join");
        let phi = s.phi(j_phis[0]).unwrap();
        assert_eq!(phi.state, PhiState::NonTrivial);
        assert_eq!(phi.result, got);
        assert_eq!(phi.operands.len(), 2);
        assert_eq!(phi.operands[&t_j], v1, "then-arm operand keyed by its EdgeId");
        assert_eq!(phi.operands[&f_j], v2, "else-arm operand keyed by its EdgeId");
        for b in [e, t, f] {
            assert!(s.block(b).phi_list.is_empty(), "no φ outside the join");
        }
        assert_eq!(nontrivial_phis(&s), vec![j_phis[0]]);
    }

    /// while loop: the header stays unsealed until the backedge is added
    /// (A2.5); its φ gets the entry value on the entry edge and the value
    /// written in the body on the backedge.
    #[test]
    fn while_loop_header_phi_backedge_operand() {
        let mut cfg = Cfg::new();
        let e = cfg.add_block();
        let h = cfg.add_block();
        let b = cfg.add_block();
        let x_blk = cfg.add_block();
        let mut s = SsaBuilder::new(&mut cfg, e);
        let x = s.new_var();
        let v_entry = s.entry_undefined(x);

        s.fill(e, Terminator::Jump { target: h });
        let e_h = s.link(e, h, normal().0, normal().1).unwrap();

        // Header (still unsealed): read x -> incomplete φ.
        let phi_val = s.read_variable(x, h);
        assert_eq!(s.incomplete_phis_of(h).len(), 1, "incomplete φ registered while unsealed");
        s.fill(h, Terminator::CondBranch { cond: phi_val, then: b, r#else: x_blk });
        let h_b = s.link(h, b, normal().0, normal().1).unwrap();
        let h_x = s.link(h, x_blk, normal().0, normal().1).unwrap();

        // Body: read x (incomplete φ in B), then write x = new value.
        let r = s.read_variable(x, b);
        let i = s.fresh_inst();
        let v_new = s.register_instruction(b, i);
        s.write_variable(x, b, v_new);
        s.fill(b, Terminator::Jump { target: h });
        // Backedge added while the header is STILL unsealed (invariant 4 / A2.5).
        assert!(!s.is_sealed(h));
        let b_h = s.link(b, h, normal().0, normal().1).unwrap();

        s.fill(x_blk, Terminator::Return { value: None });
        s.seal_all();
        assert!(s.is_sealed(h) && s.is_sealed(b));

        // Header φ: entry edge -> entry value, backedge -> value written in body.
        let h_phis = s.block(h).phi_list.clone();
        assert_eq!(h_phis.len(), 1);
        let phi = s.phi(h_phis[0]).unwrap();
        assert_eq!(phi.state, PhiState::NonTrivial);
        assert_eq!(phi.result, phi_val);
        assert_eq!(phi.operands.len(), 2);
        assert_eq!(phi.operands[&e_h], v_entry);
        assert_eq!(phi.operands[&b_h], v_new, "backedge operand is the body's write");

        // B's φ was trivial (single predecessor H) and got replaced by H's φ.
        assert_eq!(s.canonical(r), phi_val, "body read resolves through the trivial φ");
        // Read after the write in B returns the write.
        assert_eq!(s.read_variable(x, b), v_new);
        // Exit block: trivial φ -> resolves to the header φ.
        assert_eq!(s.read_variable(x, x_blk), phi_val);
        assert_eq!(nontrivial_phis(&s), vec![h_phis[0]]);
    }

    /// Nested loops: an inner diamond inside the outer loop body. The inner
    /// header's φ has three EdgeId-keyed operands (two diamond arms + inner
    /// backedge); the outer header's φ has two (entry + outer backedge).
    #[test]
    fn nested_loops_phi_nesting() {
        let mut cfg = Cfg::new();
        let e = cfg.add_block();
        let h1 = cfg.add_block();
        let a = cfg.add_block();
        let b = cfg.add_block();
        let h2 = cfg.add_block();
        let b2 = cfg.add_block();
        let b1 = cfg.add_block();
        let x_blk = cfg.add_block();
        let mut s = SsaBuilder::new(&mut cfg, e);
        let x = s.new_var();
        let v_entry = s.entry_undefined(x);

        // E -> H1
        s.fill(e, Terminator::Jump { target: h1 });
        let e_h1 = s.link(e, h1, normal().0, normal().1).unwrap();

        // Outer header: read x (incomplete φ1), branch to A or X.
        let phi1_val = s.read_variable(x, h1);
        s.fill(h1, Terminator::CondBranch { cond: phi1_val, then: a, r#else: x_blk });
        let h1_a = s.link(h1, a, normal().0, normal().1).unwrap();
        let h1_x = s.link(h1, x_blk, normal().0, normal().1).unwrap();

        // A: x = vA ; A -> H2
        let ia = s.fresh_inst();
        let v_a = s.register_instruction(a, ia);
        s.write_variable(x, a, v_a);
        s.fill(a, Terminator::Jump { target: h2 });
        let a_h2 = s.link(a, h2, normal().0, normal().1).unwrap();

        // B: x = vB ; B -> H2
        let ib = s.fresh_inst();
        let v_b = s.register_instruction(b, ib);
        s.write_variable(x, b, v_b);
        s.fill(b, Terminator::Jump { target: h2 });
        let b_h2 = s.link(b, h2, normal().0, normal().1).unwrap();
        let h1_b = s.link(h1, b, normal().0, normal().1).unwrap();

        // Inner header: read x (incomplete φ2), branch to B2 or B1.
        let phi2_val = s.read_variable(x, h2);
        s.fill(h2, Terminator::CondBranch { cond: phi2_val, then: b2, r#else: b1 });
        let h2_b2 = s.link(h2, b2, normal().0, normal().1).unwrap();
        let h2_b1 = s.link(h2, b1, normal().0, normal().1).unwrap();

        // B2: x = v2 ; backedge B2 -> H2
        let i2 = s.fresh_inst();
        let v2 = s.register_instruction(b2, i2);
        s.write_variable(x, b2, v2);
        s.fill(b2, Terminator::Jump { target: h2 });
        let b2_h2 = s.link(b2, h2, normal().0, normal().1).unwrap();

        // B1: read x (incomplete φ in B1), then x = v1 ; outer backedge B1 -> H1
        let r_b1 = s.read_variable(x, b1);
        let i1 = s.fresh_inst();
        let v1 = s.register_instruction(b1, i1);
        s.write_variable(x, b1, v1);
        s.fill(b1, Terminator::Jump { target: h1 });
        let b1_h1 = s.link(b1, h1, normal().0, normal().1).unwrap();

        s.fill(x_blk, Terminator::Return { value: None });
        s.seal_all();

        // Inner header φ2: three operands — A arm, B arm, inner backedge.
        let h2_phis = s.block(h2).phi_list.clone();
        assert_eq!(h2_phis.len(), 1);
        let phi2 = s.phi(h2_phis[0]).unwrap();
        assert_eq!(phi2.state, PhiState::NonTrivial);
        assert_eq!(phi2.result, phi2_val);
        assert_eq!(phi2.operands.len(), 3);
        assert_eq!(phi2.operands[&a_h2], v_a);
        assert_eq!(phi2.operands[&b_h2], v_b);
        assert_eq!(phi2.operands[&b2_h2], v2, "inner backedge operand");

        // Outer header φ1: entry edge + outer backedge.
        let h1_phis = s.block(h1).phi_list.clone();
        assert_eq!(h1_phis.len(), 1);
        let phi1 = s.phi(h1_phis[0]).unwrap();
        assert_eq!(phi1.state, PhiState::NonTrivial);
        assert_eq!(phi1.result, phi1_val);
        assert_eq!(phi1.operands.len(), 2);
        assert_eq!(phi1.operands[&e_h1], v_entry);
        assert_eq!(phi1.operands[&b1_h1], v1, "outer backedge operand");
        let _ = h1_a;
        let _ = h1_x;
        let _ = h2_b2;
        let _ = h2_b1;
        let _ = h1_b;

        // B1's read resolved through its trivial φ to the inner header's φ.
        assert_eq!(s.canonical(r_b1), phi2_val);
        // Exit read resolves to the outer header's φ.
        assert_eq!(s.read_variable(x, x_blk), phi1_val);
        assert_eq!(nontrivial_phis(&s).len(), 2, "exactly the two loop-header φs");
    }

    /// Diamond CFG with a PARALLEL edge A→J: the join φ carries one operand
    /// per EdgeId, so the two parallel edges are distinct operands (pc_ssa.md
    /// §2.2, A2.4).
    #[test]
    fn diamond_parallel_edges_get_distinct_edge_keyed_operands() {
        let mut cfg = Cfg::new();
        let e = cfg.add_block();
        let a = cfg.add_block();
        let b = cfg.add_block();
        let j = cfg.add_block();
        let mut s = SsaBuilder::new(&mut cfg, e);
        let x = s.new_var();
        let _entry = s.entry_undefined(x);

        let cond_i = s.fresh_inst();
        let cond = s.register_instruction(e, cond_i);
        s.fill(e, Terminator::CondBranch { cond, then: a, r#else: b });
        let _e_a = s.link(e, a, normal().0, normal().1).unwrap();
        let _e_b = s.link(e, b, normal().0, normal().1).unwrap();

        let ia = s.fresh_inst();
        let v1 = s.register_instruction(a, ia);
        s.write_variable(x, a, v1);
        s.fill(a, Terminator::Jump { target: j });
        let a_j1 = s.link(a, j, normal().0, normal().1).unwrap();
        let exc_inst = s.fresh_inst();
        let a_j2 = s.link(a, j, EdgeKind::Exceptional, {
            EdgeOrigin::Instruction { inst: exc_inst, phase: super::super::edge::TransferPhase::ExceptionalCompletion }
        }).unwrap();
        assert_ne!(a_j1, a_j2, "parallel edges have distinct EdgeIds");

        let ib = s.fresh_inst();
        let v2 = s.register_instruction(b, ib);
        s.write_variable(x, b, v2);
        s.fill(b, Terminator::Jump { target: j });
        let b_j = s.link(b, j, normal().0, normal().1).unwrap();

        s.fill(j, Terminator::Return { value: None });
        s.seal_all();

        let got = s.read_variable(x, j);
        let phi = s.phi(s.block(j).phi_list[0]).unwrap();
        assert_eq!(phi.state, PhiState::NonTrivial);
        assert_eq!(phi.result, got);
        assert_eq!(phi.operands.len(), 3, "one operand per incoming EdgeId, incl. parallel edges");
        assert_eq!(phi.operands[&a_j1], v1);
        assert_eq!(phi.operands[&a_j2], v1, "parallel edge from the same source is its own operand");
        assert_eq!(phi.operands[&b_j], v2);
    }

    /// A2.2 entry-definition policy: `var` → undefined, `let`/`const` →
    /// TDZSentinel, parameter → parameter value; each registered with its
    /// `ValueDefinition` kind and readable in the entry block.
    #[test]
    fn entry_definition_policy() {
        let mut cfg = Cfg::new();
        let e = cfg.add_block();
        let mut s = SsaBuilder::new(&mut cfg, e);
        let v_var = s.new_var();
        let v_let = s.new_var();
        let v_param = s.new_var();
        let u = s.entry_undefined(v_var);
        let t = s.entry_tdz(v_let);
        let p = s.entry_param(v_param, ParamId(7));
        assert!(matches!(s.value_def(u), Some(ValueDefinition::EntryDefinition(_))));
        assert!(matches!(s.value_def(t), Some(ValueDefinition::EntryDefinition(_))));
        assert_eq!(s.value_def(p), Some(ValueDefinition::Parameter(ParamId(7))));
        s.fill(e, Terminator::Return { value: None });
        s.seal_all();
        assert_eq!(s.read_variable(v_var, e), u);
        assert_eq!(s.read_variable(v_let, e), t);
        assert_eq!(s.read_variable(v_param, e), p);
        assert!(s.block(e).phi_list.is_empty(), "entry defs need no φ in the entry block");
    }

    /// Adversarial: reading a never-defined variable in the entry block
    /// (no entry def, no write) yields an `InternalUnreachableValue` after
    /// sealing — never the JS value `undefined` (pc_ssa.md §3.2, errata C).
    #[test]
    fn read_of_never_defined_var_yields_internal_unreachable() {
        let mut cfg = Cfg::new();
        let e = cfg.add_block();
        let mut s = SsaBuilder::new(&mut cfg, e);
        let x = s.new_var();
        s.fill(e, Terminator::Return { value: None });
        let v = s.read_variable(x, e); // entry unsealed -> incomplete φ
        s.seal_all();
        let got = s.read_variable(x, e);
        assert!(matches!(s.value_def(got), Some(ValueDefinition::InternalDefinition(_))));
        assert_ne!(got, v, "the zero-operand φ was replaced");
        let phi = s.phi(s.block(e).phi_list[0]).unwrap();
        assert_eq!(phi.state, PhiState::Trivial);
        assert!(phi.operands.is_empty());
    }

    /// Invariant 1: linking from an unfilled block panics in debug builds.
    #[test]
    #[should_panic(expected = "invariant 1")]
    fn linking_from_unfilled_block_panics_in_debug() {
        let mut cfg = Cfg::new();
        let a = cfg.add_block();
        let b = cfg.add_block();
        let mut s = SsaBuilder::new(&mut cfg, a);
        // `a` has no terminator yet: it is not filled and cannot receive a successor.
        let _ = s.link(a, b, normal().0, normal().1);
    }

    /// Invariant 2 (CORRECTION B): once a block is sealed, the CFG rejects new
    /// predecessors — the builder surfaces that error from `link`.
    #[test]
    fn sealed_block_rejects_new_predecessors() {
        let mut cfg = Cfg::new();
        let a = cfg.add_block();
        let b = cfg.add_block();
        let c = cfg.add_block();
        let mut s = SsaBuilder::new(&mut cfg, a);
        s.fill(a, Terminator::Jump { target: b });
        let _ = s.link(a, b, normal().0, normal().1).unwrap();
        s.fill(b, Terminator::Jump { target: c });
        let _ = s.link(b, c, normal().0, normal().1).unwrap();
        s.seal_all();
        assert!(s.is_sealed(b));
        s.fill(c, Terminator::Return { value: None });
        let res = s.link(c, b, normal().0, normal().1);
        assert_eq!(res, Err(CfgError::EdgeToSealedBlock));
    }
}
