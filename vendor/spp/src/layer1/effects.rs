//! SPP Layer 1 — Effect Summaries
//!
//! Every operation carries an effect summary:
//! READ, WRITE, ALLOCATE, THROW, BLOCK, ATOMIC, IO, UNKNOWN
//!
//! Parallelization legality incorporates them: a loop with unknown effects
//! cannot be proven parallel-safe, and a call to a function whose effects are
//! not in the library table is exactly that.
//!
//! # Where a call's effects come from
//!
//! A call statement's effects are resolved once, most specific source first:
//! a certified UDDP `Claim::Interprocedural` summary (a proof), then SPP's own
//! bottom-up derivation over the program's call graph
//! ([`program_proc_effects`]), then the built-in library table, and only then
//! `unknown`. The first two are what keep a loop that calls a function from
//! collapsing to "may do anything".

use crate::common::ipa::{build_call_graph, tarjan_scc, Callee, IpaProgram, IpaStmt, Proc, Slot};
use crate::layer1::cert::FunctionEffectFact;
use crate::layer1::types::EffectSummary;
use m0::ir::stmt::StmtKind;
use m0::ir::{AccessKind, Loop};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap, HashSet};

/// Effect kinds
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EffectKind {
    Read,
    Write,
    Allocate,
    Throw,
    Block,
    Atomic,
    Io,
    Unknown,
}

/// Effect with location information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Effect {
    pub kind: EffectKind,
    pub location: String,
    pub loop_level: Option<usize>,
    pub is_conditional: bool,
}

/// Effect summary for a loop
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopEffectSummary {
    pub loop_hash: String,
    pub effects: Vec<Effect>,
    pub reads: HashSet<String>,
    pub writes: HashSet<String>,
    pub allocates: HashSet<String>,
    pub throws: bool,
    pub blocks: bool,
    pub atomic: bool,
    pub io: bool,
    pub unknown: bool,
}

impl LoopEffectSummary {
    pub fn new(loop_hash: String) -> Self {
        Self {
            loop_hash,
            effects: Vec::new(),
            reads: HashSet::new(),
            writes: HashSet::new(),
            allocates: HashSet::new(),
            throws: false,
            blocks: false,
            atomic: false,
            io: false,
            unknown: false,
        }
    }

    pub fn add_effect(&mut self, effect: Effect) {
        let location = effect.location.clone();
        match effect.kind {
            EffectKind::Read => { self.reads.insert(location); }
            EffectKind::Write => { self.writes.insert(location); }
            EffectKind::Allocate => { self.allocates.insert(location); }
            EffectKind::Throw => { self.throws = true; }
            EffectKind::Block => { self.blocks = true; }
            EffectKind::Atomic => { self.atomic = true; }
            EffectKind::Io => { self.io = true; }
            EffectKind::Unknown => { self.unknown = true; }
        }
        self.effects.push(effect);
    }

    /// Fold a library call's summary into this one.
    ///
    /// The library table's *flags* (throw/block/atomic/io/unknown) and its
    /// allocations are real facts about the call and are merged. Its read/write
    /// **locations** are symbolic (`"src"`, `"dst"`), not names of arrays in
    /// this loop, so they are recorded as effects but not as loop-array
    /// reads/writes — `reads`/`writes` stay a list of the loop's own bases.
    pub fn merge_library(&mut self, lib: &LoopEffectSummary) {
        self.throws |= lib.throws;
        self.blocks |= lib.blocks;
        self.atomic |= lib.atomic;
        self.io |= lib.io;
        self.unknown |= lib.unknown;
        for allocate in &lib.allocates {
            self.allocates.insert(allocate.clone());
        }
        for effect in &lib.effects {
            self.effects.push(effect.clone());
        }
    }

    pub fn is_parallel_safe(&self) -> bool {
        !self.unknown && !self.throws && !self.blocks
    }

    pub fn can_fuse_with(&self, other: &LoopEffectSummary) -> bool {
        for w in &self.writes {
            if other.writes.contains(w) {
                return false;
            }
        }
        if self.throws || other.throws { return false; }
        if self.blocks || other.blocks { return false; }
        true
    }
}

impl From<&LoopEffectSummary> for EffectSummary {
    fn from(s: &LoopEffectSummary) -> Self {
        fn sorted(set: &HashSet<String>) -> Vec<String> {
            let mut v: Vec<String> = set.iter().cloned().collect();
            v.sort();
            v
        }
        EffectSummary {
            reads: sorted(&s.reads),
            writes: sorted(&s.writes),
            allocates: sorted(&s.allocates),
            throws: s.throws,
            blocks: s.blocks,
            atomic: s.atomic,
            io: s.io,
            unknown: s.unknown,
        }
    }
}

/// Effect summary analyzer over a real loop.
pub struct EffectAnalyzer {
    summary: LoopEffectSummary,
}

impl EffectAnalyzer {
    pub fn new(loop_: &Loop) -> Self {
        Self {
            summary: loop_effect_summary(loop_),
        }
    }

    /// Analyze effects of a loop
    pub fn analyze(&self) -> LoopEffectSummary {
        self.summary.clone()
    }
}

/// The full effect summary of a loop, with the per-effect audit trail.
pub fn loop_effect_summary(loop_: &Loop) -> LoopEffectSummary {
    loop_effect_summary_with_calls(loop_, &[], None)
}

/// The full effect summary of a loop, with the effects of the functions its
/// body calls derived from the interprocedural context rather than per-op.
///
/// Each call statement is resolved once, most specific source first:
///
/// 1. a **certified** call summary ([`FunctionEffectFact`], from a UDDP
///    `Claim::Interprocedural` artifact) — a proof, so it wins;
/// 2. the **call graph** of `program` (SPP's own bottom-up derivation, see
///    [`program_proc_effects`]) when the callee is one of its procedures;
/// 3. the built-in **library** table;
/// 4. nothing known — the call may do anything, which is exactly what
///    `unknown` means, and what makes the loop unprovable-parallel rather than
///    assumed-parallel.
///
/// A callee's global reads/writes are merged into the loop's own read/write
/// sets: a global is program-level storage, which is what a loop's access
/// bases name. A callee's formal and local names are its own, so they are not
/// — the same discipline [`LoopEffectSummary::merge_library`] applies to a
/// library call's symbolic `"src"`/`"dst"` locations.
pub fn loop_effect_summary_with_calls(
    loop_: &Loop,
    certified: &[FunctionEffectFact],
    program: Option<&IpaProgram>,
) -> LoopEffectSummary {
    let mut summary = LoopEffectSummary::new(loop_.hash());
    // A Loop's statement body is the innermost body.
    let loop_level = Some(loop_.depth.saturating_sub(1));

    for access in &loop_.body {
        let kind = match access.kind {
            AccessKind::Read => EffectKind::Read,
            AccessKind::Write => EffectKind::Write,
        };
        summary.add_effect(Effect {
            kind,
            location: access.base.clone(),
            loop_level,
            // A guarded access only executes when the guard holds.
            is_conditional: access.guard.is_some(),
        });
    }

    if let Some(stmts) = &loop_.stmts {
        let proc_effects = program.map(program_proc_effects);
        for stmt in stmts {
            let StmtKind::Call { callee, .. } = &stmt.kind else {
                continue;
            };
            if let Some(fact) = certified.iter().find(|f| &f.func == callee) {
                // 1. A certified summary: the callee's effects are proved, so
                //    the call is not unknown.
                for read in &fact.reads {
                    summary.add_effect(Effect {
                        kind: EffectKind::Read,
                        location: read.clone(),
                        loop_level,
                        is_conditional: false,
                    });
                }
                for write in &fact.writes {
                    summary.add_effect(Effect {
                        kind: EffectKind::Write,
                        location: write.clone(),
                        loop_level,
                        is_conditional: false,
                    });
                }
                continue;
            }
            let derived = proc_effects
                .as_ref()
                .zip(program)
                .and_then(|(effects, prog)| prog.proc_id(callee).map(|id| (id.index(), effects)))
                .and_then(|(id, effects)| effects.get(&id));
            if let Some(effects) = derived {
                // 2. The call graph: the callee is a procedure of the program,
                //    so its (transitive) effects are known.
                if effects.unknown {
                    summary.add_effect(Effect {
                        kind: EffectKind::Unknown,
                        location: format!("call:{}", callee),
                        loop_level,
                        is_conditional: false,
                    });
                    continue;
                }
                for read in &effects.reads {
                    summary.add_effect(Effect {
                        kind: EffectKind::Read,
                        location: read.clone(),
                        loop_level,
                        is_conditional: false,
                    });
                }
                for write in &effects.writes {
                    summary.add_effect(Effect {
                        kind: EffectKind::Write,
                        location: write.clone(),
                        loop_level,
                        is_conditional: false,
                    });
                }
                if effects.io {
                    summary.io = true;
                    summary.blocks = true;
                }
                continue;
            }
            // 3 and 4.
            match library_effects::get_library_summary(callee) {
                Some(lib) => summary.merge_library(&lib),
                // An unmodelled callee may do anything: that is exactly
                // what `unknown` means, and it is what makes the loop
                // unprovable-parallel rather than assumed-parallel.
                None => summary.add_effect(Effect {
                    kind: EffectKind::Unknown,
                    location: format!("call:{}", callee),
                    loop_level,
                    is_conditional: false,
                }),
            }
        }
    }

    summary
}

/// The read/write effects of one procedure, derived from its own statements
/// and, transitively, from the procedures it calls.
///
/// Only **global** slots appear: a formal or a local is the procedure's own
/// scalar, not storage a loop can name, so it contributes no read/write effect
/// here (the same reason a library call's symbolic locations stay out of the
/// loop's read/write sets).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcEffects {
    /// Program-global names the procedure may read.
    pub reads: BTreeSet<String>,
    /// Program-global names the procedure may write.
    pub writes: BTreeSet<String>,
    /// The procedure performs I/O.
    pub io: bool,
    /// The procedure's effects could not be derived: it makes an indirect
    /// call, or calls a procedure the program does not declare. An effect that
    /// cannot be derived is never assumed empty.
    pub unknown: bool,
}

/// Derive every procedure's effects bottom-up over the program's call graph.
///
/// The components come back in reverse topological order — every callee's
/// component before its callers' — so one pass suffices: by the time a
/// component is processed, everything reachable from it has already been
/// aggregated into its members' effects. A component's aggregate (the union of
/// its members' effects) is what propagates to its external callees, which is
/// sound for a cycle: inside one, every member's effects include every other
/// member's.
///
/// `unknown` propagates along call edges, so a caller of a procedure whose
/// effects cannot be derived cannot have its own effects derived either.
pub fn program_proc_effects(program: &IpaProgram) -> HashMap<usize, ProcEffects> {
    let mut effects: Vec<ProcEffects> = program
        .procs
        .iter()
        .map(|proc| direct_proc_effects(program, proc))
        .collect();

    let graph = build_call_graph(program);
    let mut callees: HashMap<usize, Vec<usize>> = HashMap::new();
    for (caller, callee) in &graph.edges {
        callees.entry(*caller).or_default().push(*callee);
    }

    for scc in tarjan_scc(&graph) {
        // 1. Every member absorbs its external callees' effects. Those callees
        //    sit in earlier — already complete — components.
        for &member in &scc {
            for &callee in callees.get(&member).into_iter().flatten() {
                if scc.contains(&callee) {
                    continue;
                }
                if let Some(callee_effects) = effects.get(callee).cloned() {
                    if let Some(member_effects) = effects.get_mut(member) {
                        union_into(member_effects, &callee_effects);
                    }
                }
            }
        }
        // 2. Inside a cycle every member's effects include every other
        //    member's, so the component's aggregate flows back to each of
        //    them. (Unioning a member's own effects into itself is a no-op.)
        let mut aggregate = ProcEffects::default();
        for &member in &scc {
            if let Some(e) = effects.get(member) {
                union_into(&mut aggregate, e);
            }
        }
        for &member in &scc {
            if let Some(member_effects) = effects.get_mut(member) {
                union_into(member_effects, &aggregate);
            }
        }
    }

    effects.into_iter().enumerate().collect()
}

fn union_into(into: &mut ProcEffects, from: &ProcEffects) {
    into.reads.extend(from.reads.iter().cloned());
    into.writes.extend(from.writes.iter().cloned());
    into.io |= from.io;
    into.unknown |= from.unknown;
}

/// The effects a procedure's own statements have, before the call graph is
/// walked: a global slot read or written, an I/O statement, and the calls this
/// build cannot resolve.
fn direct_proc_effects(program: &IpaProgram, proc: &Proc) -> ProcEffects {
    let mut effects = ProcEffects::default();
    for stmt in &proc.stmts {
        match stmt {
            IpaStmt::Assign { target, value } => {
                if let Some(name) = global_slot_name(program, *target) {
                    effects.writes.insert(name);
                }
                let mut read = Vec::new();
                value.slots_read(&mut read);
                for slot in read {
                    if let Some(name) = global_slot_name(program, slot) {
                        effects.reads.insert(name);
                    }
                }
            }
            IpaStmt::Call(call) => match &call.callee {
                Callee::Direct(callee) if callee.index() < program.procs.len() => {
                    // Resolved by the call-graph pass.
                }
                // An indirect call, or a call to a procedure the program does
                // not declare: the callee may touch anything.
                _ => effects.unknown = true,
            },
            IpaStmt::Io { .. } => effects.io = true,
        }
    }
    effects
}

/// The name of a *global* slot. A formal or a local is the procedure's own
/// name, not a name of storage a loop can see, so it has no effect here.
fn global_slot_name(program: &IpaProgram, slot: Slot) -> Option<String> {
    match slot {
        Slot::Global(k) => program.globals.get(k).cloned(),
        _ => None,
    }
}

/// Entry point for effect analysis.
pub fn analyze_effects(loop_: &Loop) -> EffectSummary {
    EffectSummary::from(&loop_effect_summary(loop_))
}

/// Library effect summaries
pub mod library_effects {
    use super::*;

    pub fn get_library_summary(func_name: &str) -> Option<LoopEffectSummary> {
        let lower = func_name.to_lowercase();

        if lower == "memcpy" || lower == "memmove" {
            let mut s = LoopEffectSummary::new("libc::memcpy".into());
            s.add_effect(Effect { kind: EffectKind::Read, location: "src".into(), loop_level: None, is_conditional: false });
            s.add_effect(Effect { kind: EffectKind::Write, location: "dst".into(), loop_level: None, is_conditional: false });
            return Some(s);
        }
        if lower == "memset" {
            let mut s = LoopEffectSummary::new("libc::memset".into());
            s.add_effect(Effect { kind: EffectKind::Write, location: "dst".into(), loop_level: None, is_conditional: false });
            return Some(s);
        }
        if lower == "malloc" || lower == "calloc" || lower == "realloc" {
            let mut s = LoopEffectSummary::new("libc::malloc".into());
            s.add_effect(Effect { kind: EffectKind::Allocate, location: "heap".into(), loop_level: None, is_conditional: false });
            return Some(s);
        }
        if lower == "free" {
            let mut s = LoopEffectSummary::new("libc::free".into());
            s.add_effect(Effect { kind: EffectKind::Write, location: "heap".into(), loop_level: None, is_conditional: false });
            return Some(s);
        }
        // Synchronization primitives are matched *before* the I/O substrings:
        // "pthread_mutex_lock" contains "read" (p-t-h-**r-e-a-d**), and a lock
        // is not I/O.
        if lower.contains("lock") || lower.contains("mutex") || lower.contains("cond") || lower.contains("sem") {
            let mut s = LoopEffectSummary::new(format!("pthread::{}", func_name));
            s.blocks = true;
            s.atomic = true;
            return Some(s);
        }
        if lower.contains("read") || lower.contains("write") || lower.contains("send") || lower.contains("recv") {
            let mut s = LoopEffectSummary::new(format!("libc::{}", func_name));
            s.io = true;
            s.blocks = true;
            return Some(s);
        }
        if lower.starts_with("atomic_") || lower.starts_with("__atomic_") {
            let mut s = LoopEffectSummary::new(format!("atomic::{}", func_name));
            s.atomic = true;
            return Some(s);
        }
        if lower.contains("sin") || lower.contains("cos") || lower.contains("sqrt") ||
           lower.contains("log") || lower.contains("exp") || lower.contains("pow") {
            let mut s = LoopEffectSummary::new(format!("math::{}", func_name));
            return Some(s);
        }

        None
    }

    pub fn has_known_effects(func_name: &str) -> bool {
        get_library_summary(func_name).is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use m0::ir::{Access, IV, OffsetValue, ScalarTy, ScalarVar};

    fn acc(kind: AccessKind, base: &str) -> Access {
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
            index_kind: m0::ir::IndexKind::Affine,
        }
    }

    fn loop_with(accesses: Vec<Access>, stmts: Option<Vec<m0::ir::stmt::Stmt>>) -> Loop {
        Loop {
            depth: 1,
            ivs: vec![IV::new("i", 0, 8, 1)],
            body: accesses,
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![ScalarVar { name: "i".into(), ty: ScalarTy::I64 }],
            stmts,
            atomics: vec![],
        }
    }

    #[test]
    fn reads_and_writes_come_from_the_access_kinds() {
        let l = loop_with(
            vec![
                acc(AccessKind::Read, "A"),
                acc(AccessKind::Write, "B"),
                acc(AccessKind::Read, "A"),
            ],
            None,
        );
        let e = analyze_effects(&l);
        assert_eq!(e.reads, vec!["A".to_string()]);
        assert_eq!(e.writes, vec!["B".to_string()]);
        assert!(e.allocates.is_empty());
        assert!(!e.unknown);
        assert!(!e.io);
    }

    #[test]
    fn an_empty_loop_has_no_effects() {
        let e = analyze_effects(&loop_with(vec![], None));
        assert!(e.reads.is_empty());
        assert!(e.writes.is_empty());
        assert!(!e.unknown);
    }

    #[test]
    fn an_unknown_call_makes_the_effects_unknown() {
        let l = loop_with(
            vec![acc(AccessKind::Read, "A")],
            Some(vec![m0::ir::stmt::Stmt {
                id: 0,
                kind: StmtKind::Call {
                    callee: "mystery".into(),
                    args: vec![],
                    ret: None,
                },
            }]),
        );
        let e = analyze_effects(&l);
        assert!(e.unknown, "an unmodelled callee may do anything");
        assert_eq!(e.reads, vec!["A".to_string()]);
    }

    #[test]
    fn a_known_library_call_is_not_unknown() {
        let l = loop_with(
            vec![acc(AccessKind::Read, "A")],
            Some(vec![m0::ir::stmt::Stmt {
                id: 0,
                kind: StmtKind::Call {
                    callee: "sqrt".into(),
                    args: vec![],
                    ret: None,
                },
            }]),
        );
        let e = analyze_effects(&l);
        assert!(!e.unknown);
        assert!(!e.io);
    }

    #[test]
    fn an_io_call_sets_io_and_blocks() {
        let l = loop_with(
            vec![],
            Some(vec![m0::ir::stmt::Stmt {
                id: 0,
                kind: StmtKind::Call {
                    callee: "fwrite".into(),
                    args: vec![],
                    ret: None,
                },
            }]),
        );
        let e = analyze_effects(&l);
        assert!(e.io);
        assert!(e.blocks);
        assert!(!e.unknown);
    }

    #[test]
    fn a_lock_call_sets_atomic_and_blocks() {
        let l = loop_with(
            vec![],
            Some(vec![m0::ir::stmt::Stmt {
                id: 0,
                kind: StmtKind::Call {
                    callee: "pthread_mutex_lock".into(),
                    args: vec![],
                    ret: None,
                },
            }]),
        );
        let e = analyze_effects(&l);
        assert!(e.atomic);
        assert!(e.blocks);
    }

    #[test]
    fn a_malloc_call_allocates() {
        let l = loop_with(
            vec![],
            Some(vec![m0::ir::stmt::Stmt {
                id: 0,
                kind: StmtKind::Call {
                    callee: "malloc".into(),
                    args: vec![],
                    ret: None,
                },
            }]),
        );
        let e = analyze_effects(&l);
        assert_eq!(e.allocates, vec!["heap".to_string()]);
        assert!(!e.unknown);
    }

    #[test]
    fn the_library_table_does_not_pollute_the_loops_own_read_sets() {
        // memcpy's symbolic "src"/"dst" locations are recorded as effects but
        // must not appear as arrays this loop reads or writes.
        let l = loop_with(
            vec![acc(AccessKind::Read, "A")],
            Some(vec![m0::ir::stmt::Stmt {
                id: 0,
                kind: StmtKind::Call {
                    callee: "memcpy".into(),
                    args: vec![],
                    ret: None,
                },
            }]),
        );
        let s = loop_effect_summary(&l);
        assert_eq!(s.reads.iter().cloned().collect::<Vec<_>>(), vec!["A".to_string()]);
        assert!(s.writes.is_empty());
        assert!(s.effects.iter().any(|e| e.location == "src"));
        assert!(s.effects.iter().any(|e| e.location == "call:memcpy" || e.location == "dst"));
    }

    #[test]
    fn a_guarded_access_is_conditional() {
        let guarded = Access {
    array_length: None,
            guard: Some(m0::ir::Guard {
                constraints: vec![m0::ir::Cmp { iv: 0, op: m0::ir::CmpOp::Lt, bound: 4 }],
            }),
            ..acc(AccessKind::Write, "A")
        };
        let s = loop_effect_summary(&loop_with(vec![guarded], None));
        let write = s.effects.iter().find(|e| e.kind == EffectKind::Write).unwrap();
        assert!(write.is_conditional);
    }

    #[test]
    fn the_summary_hash_is_the_loops_hash() {
        let l = loop_with(vec![acc(AccessKind::Read, "A")], None);
        assert_eq!(loop_effect_summary(&l).loop_hash, l.hash());
    }

    #[test]
    fn the_analyzer_serves_the_same_summary() {
        let l = loop_with(vec![acc(AccessKind::Read, "A")], None);
        let a = EffectAnalyzer::new(&l);
        assert_eq!(a.analyze().reads, loop_effect_summary(&l).reads);
    }

    #[test]
    fn a_parallel_safe_summary_is_one_without_unknown_or_throw() {
        let mut s = LoopEffectSummary::new("t".into());
        assert!(s.is_parallel_safe());
        s.add_effect(Effect {
            kind: EffectKind::Unknown,
            location: "call:x".into(),
            loop_level: None,
            is_conditional: false,
        });
        assert!(!s.is_parallel_safe());
    }

    #[test]
    fn test_library_effects() {
        assert!(library_effects::has_known_effects("memcpy"));
        assert!(library_effects::has_known_effects("malloc"));
        assert!(library_effects::has_known_effects("pthread_mutex_lock"));
        assert!(!library_effects::has_known_effects("user_function"));
    }

    // --- call effects: certified summaries and the call graph --------------

    use crate::common::ipa::{Callee, Call, IpaExpr, ProcId};
    use crate::layer1::cert::FunctionEffectFact;

    fn call_stmt(callee: &str) -> m0::ir::stmt::Stmt {
        m0::ir::stmt::Stmt {
            id: 0,
            kind: StmtKind::Call {
                callee: callee.into(),
                args: vec![],
                ret: None,
            },
        }
    }

    fn certified(func: &str, reads: &[&str], writes: &[&str]) -> FunctionEffectFact {
        FunctionEffectFact {
            func: func.into(),
            reads: reads.iter().map(|s| s.to_string()).collect(),
            writes: writes.iter().map(|s| s.to_string()).collect(),
        }
    }

    fn reads_of(summary: &LoopEffectSummary) -> Vec<String> {
        let mut v: Vec<String> = summary.reads.iter().cloned().collect();
        v.sort();
        v
    }

    fn writes_of(summary: &LoopEffectSummary) -> Vec<String> {
        let mut v: Vec<String> = summary.writes.iter().cloned().collect();
        v.sort();
        v
    }

    /// `main() { foo(); }` with `foo` reading global A and writing global B.
    fn call_graph_program() -> IpaProgram {
        let mut foo = Proc::new("foo", vec![], vec![]);
        foo.stmts.push(IpaStmt::Assign {
            target: Slot::Global(1),
            value: IpaExpr::Read(Slot::Global(0)),
        });
        let mut main = Proc::new("main", vec![], vec![]);
        main.stmts.push(IpaStmt::Call(Call {
            callee: Callee::Direct(ProcId(0)),
            args: vec![],
            ret: None,
        }));
        IpaProgram::new(vec!["A".into(), "B".into()], vec![foo, main], ProcId(1))
    }

    #[test]
    fn a_certified_summary_merges_the_callees_reads_and_writes() {
        let l = loop_with(
            vec![acc(AccessKind::Read, "A")],
            Some(vec![call_stmt("foo")]),
        );
        let s = loop_effect_summary_with_calls(&l, &[certified("foo", &["A"], &["B"])], None);
        assert_eq!(reads_of(&s), vec!["A".to_string()]);
        assert_eq!(writes_of(&s), vec!["B".to_string()]);
        assert!(!s.unknown, "a certified callee's effects are known");
        assert!(s.is_parallel_safe());
    }

    #[test]
    fn a_certified_summary_leaves_other_calls_unknown() {
        // One certified callee does not speak for a second, unmodelled one.
        let l = loop_with(
            vec![acc(AccessKind::Read, "A")],
            Some(vec![call_stmt("foo"), call_stmt("mystery")]),
        );
        let s = loop_effect_summary_with_calls(&l, &[certified("foo", &[], &[])], None);
        assert!(s.unknown);
        assert!(!s.is_parallel_safe());
    }

    #[test]
    fn the_certified_summary_takes_precedence_over_the_call_graph() {
        let l = loop_with(vec![], Some(vec![call_stmt("foo")]));
        let s = loop_effect_summary_with_calls(
            &l,
            &[certified("foo", &["A"], &[])],
            Some(&call_graph_program()),
        );
        assert_eq!(reads_of(&s), vec!["A".to_string()]);
        assert!(writes_of(&s).is_empty(), "the certificate is the authority");
    }

    #[test]
    fn a_callees_effects_come_from_the_call_graph() {
        let l = loop_with(vec![], Some(vec![call_stmt("foo")]));
        let s = loop_effect_summary_with_calls(&l, &[], Some(&call_graph_program()));
        assert_eq!(reads_of(&s), vec!["A".to_string()]);
        assert_eq!(writes_of(&s), vec!["B".to_string()]);
        assert!(!s.unknown, "the call graph derives the callee's effects");
        assert!(s.is_parallel_safe());
    }

    #[test]
    fn a_callee_outside_the_program_is_still_unknown() {
        let l = loop_with(vec![], Some(vec![call_stmt("elsewhere")]));
        let s = loop_effect_summary_with_calls(&l, &[], Some(&call_graph_program()));
        assert!(s.unknown);
    }

    #[test]
    fn effects_are_transitive_through_the_call_graph() {
        // main() { foo(); }  foo() { bar(); }  bar() { C = 1; }
        let mut bar = Proc::new("bar", vec![], vec![]);
        bar.stmts.push(IpaStmt::Assign {
            target: Slot::Global(2),
            value: IpaExpr::Const(1),
        });
        let mut foo = Proc::new("foo", vec![], vec![]);
        foo.stmts.push(IpaStmt::Call(Call {
            callee: Callee::Direct(ProcId(0)),
            args: vec![],
            ret: None,
        }));
        let mut main = Proc::new("main", vec![], vec![]);
        main.stmts.push(IpaStmt::Call(Call {
            callee: Callee::Direct(ProcId(1)),
            args: vec![],
            ret: None,
        }));
        let program = IpaProgram::new(
            vec!["A".into(), "B".into(), "C".into()],
            vec![bar, foo, main],
            ProcId(2),
        );

        let l = loop_with(vec![], Some(vec![call_stmt("foo")]));
        let s = loop_effect_summary_with_calls(&l, &[], Some(&program));
        assert_eq!(writes_of(&s), vec!["C".to_string()]);
        assert!(!s.unknown);
    }

    #[test]
    fn recursion_terminates_and_still_derives_effects() {
        // foo() { foo(); C = 1; } — a self-call must not hang the fixpoint.
        let mut foo = Proc::new("foo", vec![], vec![]);
        foo.stmts.push(IpaStmt::Call(Call {
            callee: Callee::Direct(ProcId(0)),
            args: vec![],
            ret: None,
        }));
        foo.stmts.push(IpaStmt::Assign {
            target: Slot::Global(0),
            value: IpaExpr::Const(1),
        });
        let program = IpaProgram::new(vec!["C".into()], vec![foo], ProcId(0));

        let l = loop_with(vec![], Some(vec![call_stmt("foo")]));
        let s = loop_effect_summary_with_calls(&l, &[], Some(&program));
        assert_eq!(writes_of(&s), vec!["C".to_string()]);
        assert!(!s.unknown);
    }

    #[test]
    fn an_indirect_call_makes_the_callees_effects_unknown() {
        let mut foo = Proc::new("foo", vec![], vec![]);
        foo.stmts.push(IpaStmt::Call(Call {
            callee: Callee::Indirect(IpaExpr::Read(Slot::Global(0))),
            args: vec![],
            ret: None,
        }));
        let program = IpaProgram::new(vec!["A".into()], vec![foo], ProcId(0));

        let l = loop_with(vec![], Some(vec![call_stmt("foo")]));
        let s = loop_effect_summary_with_calls(&l, &[], Some(&program));
        assert!(s.unknown, "an unresolvable callee may touch anything");
        assert!(!s.is_parallel_safe());
    }

    #[test]
    fn a_call_to_an_undeclared_procedure_is_unknown() {
        let mut foo = Proc::new("foo", vec![], vec![]);
        foo.stmts.push(IpaStmt::Call(Call {
            callee: Callee::Direct(ProcId(99)),
            args: vec![],
            ret: None,
        }));
        let program = IpaProgram::new(vec!["A".into()], vec![foo], ProcId(0));

        let effects = program_proc_effects(&program);
        assert!(effects[&0].unknown);
        let l = loop_with(vec![], Some(vec![call_stmt("foo")]));
        let s = loop_effect_summary_with_calls(&l, &[], Some(&program));
        assert!(s.unknown);
    }

    #[test]
    fn a_callees_io_reaches_the_loop_summary() {
        let mut foo = Proc::new("foo", vec![], vec![]);
        foo.stmts.push(IpaStmt::Io {
            channel: "out".into(),
            kind: crate::common::ipa::IoKind::Write,
        });
        let program = IpaProgram::new(vec![], vec![foo], ProcId(0));

        let l = loop_with(vec![], Some(vec![call_stmt("foo")]));
        let s = loop_effect_summary_with_calls(&l, &[], Some(&program));
        assert!(s.io);
        assert!(s.blocks);
        assert!(!s.unknown);
    }

    #[test]
    fn a_callees_formals_and_locals_are_not_loop_arrays() {
        // foo writes its own local: a scalar, not storage the loop can name.
        let mut foo = Proc::new("foo", vec!["a".into()], vec!["l0".into()]);
        foo.stmts.push(IpaStmt::Assign {
            target: Slot::Local(0),
            value: IpaExpr::Read(Slot::Param(0)),
        });
        let program = IpaProgram::new(vec!["A".into()], vec![foo], ProcId(0));

        let effects = program_proc_effects(&program);
        assert!(effects[&0].reads.is_empty());
        assert!(effects[&0].writes.is_empty());
        assert!(!effects[&0].unknown);

        let l = loop_with(vec![], Some(vec![call_stmt("foo")]));
        let s = loop_effect_summary_with_calls(&l, &[], Some(&program));
        assert!(s.writes.is_empty());
        assert!(!s.unknown);
    }

    #[test]
    fn program_proc_effects_derives_globals_only() {
        let program = call_graph_program();
        let effects = program_proc_effects(&program);
        assert_eq!(
            effects[&0].reads.iter().cloned().collect::<Vec<_>>(),
            vec!["A".to_string()]
        );
        assert_eq!(
            effects[&0].writes.iter().cloned().collect::<Vec<_>>(),
            vec!["B".to_string()]
        );
        // main calls foo, so it inherits foo's effects.
        assert_eq!(
            effects[&1].writes.iter().cloned().collect::<Vec<_>>(),
            vec!["B".to_string()]
        );
        assert!(!effects[&1].unknown);
    }

    #[test]
    fn no_program_and_no_certificate_keeps_the_per_op_behaviour() {
        let l = loop_with(vec![], Some(vec![call_stmt("foo")]));
        let s = loop_effect_summary_with_calls(&l, &[], None);
        assert!(s.unknown);
        assert!(s.effects.iter().any(|e| e.location == "call:foo"));
    }
}
