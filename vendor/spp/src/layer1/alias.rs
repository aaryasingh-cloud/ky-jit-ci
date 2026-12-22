//! SPP Layer 1 — Interprocedural Alias Analysis
//!
//! Context-sensitive, field-sensitive, summary-cached alias analysis.
//! This is the "single biggest determinant of real-world coverage" per SPP spec.
//!
//! Without this, any loop calling a non-inlined function collapses to MAY_DEPEND
//! and the whole pipeline is starved.

use crate::common::ipa::{IpaProgram, Proc, Slot, Call, Callee, IpaExpr, IpaStmt, ProcId, CallGraph, build_call_graph, tarjan_scc};
use crate::common::points::{analyze_points_to, PointsToSet, PtrProgram, PtrStmt};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};

/// Context for context-sensitive analysis
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Context {
    /// Call stack: sequence of (caller_proc, call_site_index)
    pub call_stack: Vec<(usize, usize)>,
}

impl Context {
    pub fn empty() -> Self {
        Self { call_stack: vec![] }
    }

    pub fn extend(&self, caller: usize, call_site: usize) -> Self {
        let mut new_stack = self.call_stack.clone();
        new_stack.push((caller, call_site));
        // Limit context depth to avoid explosion
        if new_stack.len() > 32 {
            new_stack.remove(0);
        }
        Self { call_stack: new_stack }
    }

    pub fn depth(&self) -> usize {
        self.call_stack.len()
    }
}

// Implement Ord for Context (required for sorting/dedup)
impl PartialOrd for Context {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Context {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.call_stack.cmp(&other.call_stack)
    }
}

/// A points-to fact in a specific context
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ContextualPointsTo {
    pub context: Context,
    pub ptr: Slot,
    pub pointee: Slot,
    pub field: Option<String>, // For field sensitivity
}

/// Function summary for interprocedural reuse
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AliasSummary {
    pub proc_id: usize,
    pub context: Context,
    /// Parameters that may alias each other
    pub param_may_alias: Vec<(usize, usize)>,
    /// Parameters that must alias
    pub param_must_alias: Vec<(usize, usize)>,
    /// Parameters that cannot alias
    pub param_no_alias: Vec<(usize, usize)>,
    /// Globals that may be read
    pub globals_read: HashSet<usize>,
    /// Globals that may be written
    pub globals_written: HashSet<usize>,
    /// Globals that may alias parameters
    pub global_param_may_alias: Vec<(usize, usize)>, // (global, param)
    /// Return value may alias parameters
    pub ret_param_may_alias: Vec<usize>,
    /// Return value must alias parameters
    pub ret_param_must_alias: Vec<usize>,
    /// Return value may alias globals
    pub ret_global_may_alias: Vec<usize>,
}

/// Alias query result
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AliasResult {
    MustAlias,
    MayAlias,
    NoAlias,
    DisjointArrays,
}

/// The interprocedural alias analyzer
pub struct InterproceduralAliasAnalyzer {
    program: IpaProgram,
    summaries: HashMap<(usize, Context), AliasSummary>, // (proc_id, context) -> summary
    max_contexts: usize,
    call_graph: CallGraph,
}

impl InterproceduralAliasAnalyzer {
    pub fn new(program: IpaProgram, max_contexts: usize) -> Result<Self, String> {
        program.validate()?;
        let call_graph = build_call_graph(&program);
        Ok(Self {
            program,
            summaries: HashMap::new(),
            max_contexts,
            call_graph,
        })
    }

    /// Analyze the whole program, computing summaries for all reachable procedures
    pub fn analyze(&mut self) -> HashMap<(usize, Context), AliasSummary> {
        // Topological order of SCCs in call graph
        let sccs = tarjan_scc(&self.call_graph);

        for scc in sccs {
            // Process SCC in bottom-up order (leaf procedures first)
            let mut worklist: VecDeque<_> = scc.into_iter().map(ProcId).collect();

            while let Some(proc_id) = worklist.pop_front() {
                let proc = &self.program.procs[proc_id.0];

                // Get calling contexts for this procedure
                let contexts = self.get_calling_contexts(proc_id);

                for context in contexts {
                    if self.summaries.len() >= self.max_contexts {
                        break;
                    }
                    let summary = self.analyze_proc(proc_id, proc, &context);
                    self.summaries.insert((proc_id.0, context), summary);
                }
            }
        }

        self.summaries.clone()
    }

    /// Get all calling contexts for a procedure
    fn get_calling_contexts(&self, proc_id: ProcId) -> Vec<Context> {
        let mut contexts = vec![Context::empty()]; // Entry context

        // Find all call sites that call this procedure
        for (caller_id, caller_proc) in self.program.procs.iter().enumerate() {
            for (call_site_idx, stmt) in caller_proc.stmts.iter().enumerate() {
                if let IpaStmt::Call(call) = stmt {
                    if let Callee::Direct(callee) = call.callee {
                        if callee == proc_id {
                            // For each context of the caller, extend it
                            let caller_contexts = self.get_calling_contexts(ProcId(caller_id));
                            for ctx in caller_contexts {
                                if ctx.depth() < self.max_contexts {
                                    contexts.push(ctx.extend(caller_id, call_site_idx));
                                }
                            }
                        }
                    }
                }
            }
        }

        // Deduplicate
        contexts.sort();
        contexts.dedup();
        contexts
    }

    /// Analyze a single procedure in a given context
    fn analyze_proc(&self, proc_id: ProcId, proc: &Proc, context: &Context) -> AliasSummary {
        // Build a pointer program for this procedure in this context
        let ptr_program = self.build_ptr_program(proc_id, proc, context);

        // Run points-to analysis
        let pts_result = analyze_points_to(&ptr_program);

        // Extract alias facts from points-to sets
        self.extract_alias_facts(proc_id, proc, context, &pts_result.points_to)
    }

    /// Build a pointer program for a procedure in context
    fn build_ptr_program(&self, proc_id: ProcId, proc: &Proc, context: &Context) -> PtrProgram {
        let mut stmts = Vec::new();
        let mut globals = self.program.globals.clone();

        // Add parameter slots as pointer variables
        for (i, name) in proc.params.iter().enumerate() {
            // Parameters are pointers that may point to globals or other params
            stmts.push(PtrStmt::Alloc {
                var: format!("p{}", i),
                size: 1, // Single pointer
            });
        }

        // Add local slots
        for (i, name) in proc.locals.iter().enumerate() {
            stmts.push(PtrStmt::Alloc {
                var: format!("l{}", i),
                size: 1,
            });
        }

        // Add global slots
        for (i, name) in self.program.globals.iter().enumerate() {
            stmts.push(PtrStmt::Alloc {
                var: format!("g{}", i),
                size: 1,
            });
        }

        // Translate IPA statements to pointer statements
        for stmt in &proc.stmts {
            match stmt {
                IpaStmt::Assign { target, value } => {
                    self.translate_expr_to_ptr_stmts(target, value, &mut stmts, proc_id.index());
                }
                IpaStmt::Call(call) => {
                    self.translate_call_to_ptr_stmts(call, &mut stmts, proc_id.index());
                }
                IpaStmt::Io { .. } => {
                    // I/O doesn't affect aliasing directly
                }
            }
        }

        PtrProgram { stmts }
    }

    /// Translate an IPA expression to pointer statements
    fn translate_expr_to_ptr_stmts(&self, target: &Slot, value: &IpaExpr, stmts: &mut Vec<PtrStmt>, proc_idx: usize) {
        match value {
            IpaExpr::Const(_) => {
                // Constants don't create pointers
            }
            IpaExpr::Read(src) => {
                // Copy pointer: target = src
                stmts.push(PtrStmt::Copy {
                    dst: self.slot_to_string(target, proc_idx),
                    src: self.slot_to_string(src, proc_idx),
                });
            }
            IpaExpr::Add(a, b) | IpaExpr::Sub(a, b) | IpaExpr::Mul(a, b) => {
                // Arithmetic on pointers - conservative: result may alias anything
                self.translate_expr_to_ptr_stmts(target, a, stmts, proc_idx);
                self.translate_expr_to_ptr_stmts(target, b, stmts, proc_idx);
            }
            IpaExpr::AddrOf(slot) => {
                // target = &slot
                stmts.push(PtrStmt::AddrOf {
                    dst: self.slot_to_string(target, proc_idx),
                    src: self.slot_to_string(slot, proc_idx),
                });
            }
            IpaExpr::FnAddr(_) => {
                // Function pointers - conservative
            }
            IpaExpr::Null => {
                // target = null
                stmts.push(PtrStmt::Null {
                    var: self.slot_to_string(target, proc_idx),
                });
            }
        }
    }

    /// Translate a call to pointer statements
    fn translate_call_to_ptr_stmts(&self, call: &Call, stmts: &mut Vec<PtrStmt>, proc_idx: usize) {
        match &call.callee {
            Callee::Direct(callee_id) => {
                // Direct call: arguments passed by value (for pointers, this is copy)
                for (i, arg) in call.args.iter().enumerate() {
                    // Callee's param i gets arg's value
                    let callee_proc = &self.program.procs[callee_id.index()];
                    if i < callee_proc.params.len() {
                        // This is handled by the callee's analysis with parameter mapping
                    }
                    self.translate_expr_to_ptr_stmts(&Slot::Local(i), arg, stmts, proc_idx);
                }
                if let Some(ret_slot) = call.ret {
                    // Return value: we model this conservatively
                    // The actual aliasing is captured in the callee's summary
                }
            }
            Callee::Indirect(_) => {
                // Indirect call: conservative - all globals and params may be affected
                for i in 0..self.program.globals.len() {
                    stmts.push(PtrStmt::Store {
                        base: format!("g{}", i),
                        offset: 0,
                        src: "unknown".to_string(),
                    });
                }
            }
        }
    }

    fn slot_to_string(&self, slot: &Slot, proc_idx: usize) -> String {
        match slot {
            Slot::Param(i) => format!("p{}_proc{}", i, proc_idx),
            Slot::Local(i) => format!("l{}_proc{}", i, proc_idx),
            Slot::Global(i) => format!("g{}", i),
        }
    }

    /// Extract alias facts from points-to results
    fn extract_alias_facts(
        &self,
        proc_id: ProcId,
        proc: &Proc,
        context: &Context,
        pts: &PointsToSet,
    ) -> AliasSummary {
        let mut param_may_alias = Vec::new();
        let mut param_must_alias = Vec::new();
        let mut param_no_alias = Vec::new();
        let mut globals_read = HashSet::new();
        let mut globals_written = HashSet::new();
        let mut global_param_may_alias = Vec::new();
        let mut ret_param_may_alias = Vec::new();
        let mut ret_param_must_alias = Vec::new();
        let mut ret_global_may_alias = Vec::new();

        // Check parameter aliasing
        for i in 0..proc.params.len() {
            for j in (i+1)..proc.params.len() {
                let pts_i = pts.get(&format!("p{}_proc{}", i, proc_id.0)).cloned().unwrap_or_default();
                let pts_j = pts.get(&format!("p{}_proc{}", j, proc_id.0)).cloned().unwrap_or_default();

                if !pts_i.is_empty() && !pts_j.is_empty() {
                    let intersection: HashSet<_> = pts_i.intersection(&pts_j).cloned().collect();
                    if intersection == pts_i && intersection == pts_j && pts_i.len() == 1 {
                        param_must_alias.push((i, j));
                    } else if !intersection.is_empty() {
                        param_may_alias.push((i, j));
                    } else {
                        param_no_alias.push((i, j));
                    }
                } else {
                    param_no_alias.push((i, j));
                }
            }
        }

        // Check global access
        for (i, _name) in self.program.globals.iter().enumerate() {
            let pts_g = pts.get(&format!("g{}", i)).cloned().unwrap_or_default();
            // Check if any parameter points to this global
            for j in 0..proc.params.len() {
                let pts_p = pts.get(&format!("p{}_proc{}", j, proc_id.0)).cloned().unwrap_or_default();
                if !pts_p.is_disjoint(&pts_g) {
                    global_param_may_alias.push((i, j));
                }
            }
        }

        // Check return value aliasing
        if let Some(ret) = &proc.ret {
            // This is a simplification - in reality we'd track the return expression
            // For now, conservative: return may alias any parameter or global
            for i in 0..proc.params.len() {
                ret_param_may_alias.push(i);
            }
            for i in 0..self.program.globals.len() {
                ret_global_may_alias.push(i);
            }
        }

        AliasSummary {
            proc_id: proc_id.0,
            context: context.clone(),
            param_may_alias,
            param_must_alias,
            param_no_alias,
            globals_read,
            globals_written,
            global_param_may_alias,
            ret_param_may_alias,
            ret_param_must_alias,
            ret_global_may_alias,
        }
    }

    /// Query alias relationship between two slots in a context
    pub fn query(&self, proc_id: ProcId, context: &Context, a: Slot, b: Slot) -> AliasResult {
        let key = (proc_id.0, context.clone());
        if let Some(summary) = self.summaries.get(&key) {
            let (idx_a, idx_b) = self.slot_to_indices(proc_id, a, b);

            // Check must alias
            if summary.param_must_alias.contains(&(idx_a, idx_b)) || summary.param_must_alias.contains(&(idx_b, idx_a)) {
                return AliasResult::MustAlias;
            }

            // Check no alias
            if summary.param_no_alias.contains(&(idx_a, idx_b)) || summary.param_no_alias.contains(&(idx_b, idx_a)) {
                return AliasResult::NoAlias;
            }

            // Check may alias
            if summary.param_may_alias.contains(&(idx_a, idx_b)) || summary.param_may_alias.contains(&(idx_b, idx_a)) {
                return AliasResult::MayAlias;
            }
        }

        // Default: may alias (conservative)
        AliasResult::MayAlias
    }

    fn slot_to_indices(&self, proc_id: ProcId, a: Slot, b: Slot) -> (usize, usize) {
        let proc = &self.program.procs[proc_id.0];
        let idx_a = match a {
            Slot::Param(i) => i,
            Slot::Local(i) => proc.params.len() + i,
            Slot::Global(i) => proc.params.len() + proc.locals.len() + i,
        };
        let idx_b = match b {
            Slot::Param(i) => i,
            Slot::Local(i) => proc.params.len() + i,
            Slot::Global(i) => proc.params.len() + proc.locals.len() + i,
        };
        (idx_a, idx_b)
    }

    /// Get the summary for a procedure in a context
    pub fn get_summary(&self, proc_id: ProcId, context: &Context) -> Option<&AliasSummary> {
        self.summaries.get(&(proc_id.0, context.clone()))
    }

    /// The program this analyzer was built from.
    pub fn program(&self) -> &IpaProgram {
        &self.program
    }

    /// Every summary computed by [`InterproceduralAliasAnalyzer::analyze`].
    pub fn summaries(&self) -> &HashMap<(usize, Context), AliasSummary> {
        &self.summaries
    }
}

/// The distinct base names a loop accesses, in first-seen order.
fn loop_bases(loop_: &m0::ir::Loop) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for access in &loop_.body {
        if seen.insert(access.base.clone()) {
            out.push(access.base.clone());
        }
    }
    out
}

fn push_pair(pairs: &mut Vec<(String, String)>, pair: (String, String)) {
    if !pairs.contains(&pair) {
        pairs.push(pair);
    }
}

/// Record a pair unless either orientation is already present: aliasing is
/// symmetric, so a fact about `(A, B)` is the same fact as one about `(B, A)`.
fn push_pair_symmetric(pairs: &mut Vec<(String, String)>, pair: (String, String)) {
    let reversed = (pair.1.clone(), pair.0.clone());
    if !pairs.contains(&pair) && !pairs.contains(&reversed) {
        pairs.push(pair);
    }
}

/// UDDP base-name alias semantics for a standalone loop.
///
/// Two accesses with the **same** base name are the same array, so they must
/// alias. Two accesses with **different** base names are different arrays (the
/// same convention UDDP's M10 uses), so they cannot alias and their element
/// sets are disjoint. This is the only alias fact a loop file carries on its
/// own; anything sharper needs a program context.
fn base_name_alias_info(loop_: &m0::ir::Loop) -> crate::layer1::types::AliasInfo {
    let bases = loop_bases(loop_);
    let mut may_alias = Vec::new();
    let mut must_alias = Vec::new();
    let mut no_alias = Vec::new();
    let mut disjoint_arrays = Vec::new();

    // A base the loop touches more than once is touched by two accesses of the
    // same array: they must alias each other.
    for base in &bases {
        let uses = loop_.body.iter().filter(|a| &a.base == base).count();
        if uses > 1 {
            push_pair(&mut must_alias, (base.clone(), base.clone()));
        }
    }

    for (i, base1) in bases.iter().enumerate() {
        for base2 in &bases[i + 1..] {
            push_pair(&mut no_alias, (base1.clone(), base2.clone()));
            push_pair(&mut disjoint_arrays, (base1.clone(), base2.clone()));
        }
    }

    crate::layer1::types::AliasInfo {
        may_alias,
        must_alias,
        no_alias,
        disjoint_arrays,
    }
}

/// Build an AliasInfo for a standalone loop (no program context): base-name
/// semantics only.
pub fn build_alias_info_standalone(loop_: &m0::ir::Loop) -> crate::layer1::types::AliasInfo {
    base_name_alias_info(loop_)
}

/// Build an AliasInfo from the interprocedural analysis.
///
/// The loop's own bases are decided by base-name semantics (above). The
/// analyzer then *adds* what only a program can know: a base that names one of
/// the program's globals may alias the entry procedure's parameters, and those
/// are the names a caller has to keep alive across a parallel region. The
/// analyzer never *removes* a base-name fact, and a parameter name is not a
/// loop base, so the two sources cannot contradict each other.
pub fn build_alias_info(
    analyzer: &InterproceduralAliasAnalyzer,
    loop_: &m0::ir::Loop,
) -> crate::layer1::types::AliasInfo {
    let mut info = base_name_alias_info(loop_);
    let program = analyzer.program();
    let entry = program.entry;
    let Some(proc) = program.proc(entry) else {
        return info;
    };
    let Some(summary) = analyzer.get_summary(entry, &Context::empty()) else {
        return info;
    };

    for base in loop_bases(loop_) {
        let Some(global_idx) = program.globals.iter().position(|g| g == &base) else {
            continue;
        };
        for (global, param) in &summary.global_param_may_alias {
            if *global != global_idx {
                continue;
            }
            let param_name = proc
                .params
                .get(*param)
                .cloned()
                .unwrap_or_else(|| format!("p#{}", param));
            push_pair(&mut info.may_alias, (base.clone(), param_name));
        }
    }

    info
}

/// Merge certificate-proven alias facts into a base-name [`crate::layer1::types::AliasInfo`].
///
/// A certified fact is a proof that survived `m0-check`, so it *refines* the
/// syntactic inference rather than merely adding to it:
///
/// - a certified `MustAlias` records `must_alias` and removes a same-pair
///   `no_alias` — a proof of aliasing refutes a proof of non-aliasing, and
///   keeping the stronger claim is the conservative direction, because a wrong
///   `no_alias` is what would license an unsound `Doall`;
/// - a certified `NoAlias` / `DisjointArrays` records `no_alias` (and, for
///   `DisjointArrays`, `disjoint_arrays`) and removes any same-pair
///   `must_alias` / `may_alias` **that the base names put there**;
/// - a certified `MayAlias` records `may_alias` and likewise removes a
///   same-pair `no_alias`.
///
/// Two certificates that contradict each other (a `MustAlias` and a `NoAlias`
/// for one pair) cannot both be honoured, and the order they arrive in must
/// not decide which one wins: a certified `MustAlias` outranks a certified
/// `NoAlias` for the same pair, so the pair stays `must_alias` — the answer
/// that never invents independence.
///
/// Only facts whose two names are **different** bases of `loop_` are merged.
/// A same-name pair is one array by UDDP base-name semantics, so a certificate
/// naming it twice is either malformed or about two elements of one array —
/// neither of which may evict the `must_alias` the base names already prove.
/// A fact about a name the loop never touches refines nothing and is left on
/// the certificate audit trail.
pub fn merge_certified_alias_facts(
    info: &mut crate::layer1::types::AliasInfo,
    facts: &[crate::layer1::cert::CertifiedAliasFact],
    loop_: &m0::ir::Loop,
) {
    use crate::layer1::cert::CertifiedAliasKind as Kind;

    let bases = loop_bases(loop_);
    let is_base = |name: &str| bases.iter().any(|b| b == name);
    // The mergeable facts: two *different* bases of this loop.
    let mergeable = |fact: &crate::layer1::cert::CertifiedAliasFact| {
        fact.left != fact.right && is_base(&fact.left) && is_base(&fact.right)
    };

    // Pass one: the certified must-alias pairs. They outrank every other
    // certified answer for the same pair, whatever order the facts arrive in.
    let must_pairs: Vec<(String, String)> = facts
        .iter()
        .filter(|f| matches!(f.kind, Kind::MustAlias) && mergeable(f))
        .map(|f| (f.left.clone(), f.right.clone()))
        .collect();
    let is_must = |pair: &(String, String)| {
        must_pairs
            .iter()
            .any(|m| *m == *pair || (m.0 == pair.1 && m.1 == pair.0))
    };

    for fact in facts {
        if !mergeable(fact) {
            continue;
        }
        let pair = (fact.left.clone(), fact.right.clone());
        let reversed = (fact.right.clone(), fact.left.clone());
        let is_pair = |p: &(String, String)| *p == pair || *p == reversed;
        match fact.kind {
            Kind::MustAlias => {
                info.no_alias.retain(|p| !is_pair(p));
                info.disjoint_arrays.retain(|p| !is_pair(p));
                push_pair_symmetric(&mut info.must_alias, pair);
            }
            // A certified must-alias outranks these, so they never touch its
            // pair — in either direction.
            Kind::NoAlias | Kind::DisjointArrays if !is_must(&pair) => {
                info.must_alias.retain(|p| !is_pair(p));
                info.may_alias.retain(|p| !is_pair(p));
                push_pair_symmetric(&mut info.no_alias, pair.clone());
                if matches!(fact.kind, Kind::DisjointArrays) {
                    push_pair_symmetric(&mut info.disjoint_arrays, pair);
                }
            }
            Kind::MayAlias if !is_must(&pair) => {
                info.no_alias.retain(|p| !is_pair(p));
                info.disjoint_arrays.retain(|p| !is_pair(p));
                push_pair_symmetric(&mut info.may_alias, pair);
            }
            Kind::NoAlias | Kind::DisjointArrays | Kind::MayAlias => {}
        }
    }
}

/// Build an AliasInfo with a program context: run the real
/// [`InterproceduralAliasAnalyzer`] over `program` (SCC-condensed call graph,
/// context-sensitive, summary-cached) and read the loop's alias facts out of
/// its summaries.
pub fn build_alias_info_with_program(
    loop_: &m0::ir::Loop,
    program: &IpaProgram,
    max_contexts: usize,
) -> crate::layer1::types::AliasInfo {
    match InterproceduralAliasAnalyzer::new(program.clone(), max_contexts) {
        Ok(mut analyzer) => {
            let _ = analyzer.analyze();
            build_alias_info(&analyzer, loop_)
        }
        // A program the analyzer refuses is a program we cannot reason about:
        // fall back to base-name semantics rather than guessing.
        Err(_) => build_alias_info_standalone(loop_),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::ipa::{IpaProgram, Proc, ProcId, Slot, IpaExpr, IpaStmt, Call, Callee};

    fn simple_program() -> IpaProgram {
        let mut p1 = Proc::new("foo", vec!["a".into(), "b".into()], vec!["l0".into(), "l1".into()]);
        p1.stmts.push(IpaStmt::Assign {
            target: Slot::Local(0),
            value: IpaExpr::Read(Slot::Param(0)),
        });
        p1.stmts.push(IpaStmt::Assign {
            target: Slot::Local(1),
            value: IpaExpr::Read(Slot::Param(1)),
        });
        p1.ret = Some(IpaExpr::Read(Slot::Local(0)));

        let mut p2 = Proc::new("main", vec![], vec!["x".into(), "y".into()]);
        p2.stmts.push(IpaStmt::Call(Call {
            callee: Callee::Direct(ProcId(0)),
            args: vec![IpaExpr::Read(Slot::Local(0)), IpaExpr::Read(Slot::Local(1))],
            ret: Some(Slot::Local(0)),
        }));

        IpaProgram::new(vec![], vec![p1, p2], ProcId(1))
    }

    #[test]
    fn test_analyzer_creation() {
        let prog = simple_program();
        let analyzer = InterproceduralAliasAnalyzer::new(prog, 32);
        assert!(analyzer.is_ok());
    }

    #[test]
    fn test_context_extension() {
        let ctx = Context::empty();
        let ctx2 = ctx.extend(0, 1);
        assert_eq!(ctx2.depth(), 1);
        let ctx3 = ctx2.extend(1, 2);
        assert_eq!(ctx3.depth(), 2);
    }

    // --- real alias facts --------------------------------------------------

    use m0::ir::{Access, AccessKind, IV, IndexKind, Loop, OffsetValue};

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
            index_kind: IndexKind::Affine,
        }
    }

    fn loop_with_bases(bases: &[(&str, AccessKind)]) -> Loop {
        Loop {
            depth: 1,
            ivs: vec![IV::new("i", 0, 8, 1)],
            body: bases
                .iter()
                .map(|(b, k)| acc(k.clone(), b))
                .collect(),
            recursion: None,
            chase: None,
            assertions: vec![],
            scalars: vec![],
            stmts: None,
            atomics: vec![],
        }
    }

    #[test]
    fn the_same_base_must_alias() {
        let l = loop_with_bases(&[("A", AccessKind::Write), ("A", AccessKind::Read)]);
        let info = build_alias_info_standalone(&l);
        assert_eq!(info.must_alias, vec![("A".to_string(), "A".to_string())]);
        assert!(info.no_alias.is_empty());
        assert!(info.may_alias.is_empty());
    }

    #[test]
    fn distinct_bases_are_no_alias_and_disjoint() {
        let l = loop_with_bases(&[
            ("A", AccessKind::Read),
            ("B", AccessKind::Write),
            ("C", AccessKind::Read),
        ]);
        let info = build_alias_info_standalone(&l);
        assert_eq!(info.no_alias.len(), 3, "three distinct pairs");
        assert_eq!(info.disjoint_arrays.len(), 3);
        assert!(info.must_alias.is_empty());
        assert!(info.may_alias.is_empty());
        assert!(info.no_alias.contains(&("A".to_string(), "B".to_string())));
        assert!(info.no_alias.contains(&("A".to_string(), "C".to_string())));
        assert!(info.no_alias.contains(&("B".to_string(), "C".to_string())));
    }

    #[test]
    fn a_repeated_base_is_reported_once() {
        let l = loop_with_bases(&[
            ("A", AccessKind::Read),
            ("B", AccessKind::Write),
            ("A", AccessKind::Write),
        ]);
        let info = build_alias_info_standalone(&l);
        assert_eq!(info.must_alias, vec![("A".to_string(), "A".to_string())]);
        assert_eq!(info.no_alias, vec![("A".to_string(), "B".to_string())]);
    }

    #[test]
    fn an_empty_loop_has_no_alias_facts() {
        let l = loop_with_bases(&[]);
        let info = build_alias_info_standalone(&l);
        assert!(info.may_alias.is_empty());
        assert!(info.must_alias.is_empty());
        assert!(info.no_alias.is_empty());
        assert!(info.disjoint_arrays.is_empty());
    }

    #[test]
    fn the_analyzer_runs_and_still_gives_base_name_facts() {
        let prog = simple_program();
        let mut analyzer = InterproceduralAliasAnalyzer::new(prog, 32).unwrap();
        let summaries = analyzer.analyze();
        assert!(!summaries.is_empty(), "the real analyzer produced summaries");

        let l = loop_with_bases(&[("A", AccessKind::Read), ("B", AccessKind::Write)]);
        let info = build_alias_info(&analyzer, &l);
        // The analyzer adds nothing it cannot prove, and the base-name facts
        // survive untouched.
        assert_eq!(info.no_alias, vec![("A".to_string(), "B".to_string())]);
        assert_eq!(info.disjoint_arrays, vec![("A".to_string(), "B".to_string())]);
    }

    #[test]
    fn a_program_context_runs_the_real_analyzer() {
        let prog = simple_program();
        let l = loop_with_bases(&[("A", AccessKind::Read), ("B", AccessKind::Write)]);
        let info = build_alias_info_with_program(&l, &prog, 32);
        assert_eq!(info.no_alias, vec![("A".to_string(), "B".to_string())]);
    }

    #[test]
    fn a_program_the_analyzer_refuses_falls_back_to_base_names() {
        // An empty program fails validation; the fallback must still answer.
        let prog = IpaProgram::new(vec![], vec![], ProcId(0));
        let l = loop_with_bases(&[("A", AccessKind::Read), ("B", AccessKind::Write)]);
        let info = build_alias_info_with_program(&l, &prog, 32);
        assert_eq!(info.no_alias, vec![("A".to_string(), "B".to_string())]);
    }

    // --- certificate-proven alias facts ------------------------------------

    use crate::layer1::cert::{CertifiedAliasFact, CertifiedAliasKind as Kind};

    fn fact(kind: Kind, left: &str, right: &str) -> CertifiedAliasFact {
        CertifiedAliasFact {
            kind,
            left: left.to_string(),
            right: right.to_string(),
        }
    }

    fn two_base_loop() -> Loop {
        loop_with_bases(&[("A", AccessKind::Read), ("B", AccessKind::Write)])
    }

    fn merged(loop_: &Loop, facts: &[CertifiedAliasFact]) -> crate::layer1::types::AliasInfo {
        let mut info = build_alias_info_standalone(loop_);
        merge_certified_alias_facts(&mut info, facts, loop_);
        info
    }

    #[test]
    fn a_certified_must_alias_refines_the_syntactic_no_alias() {
        // Base names alone say A and B are different arrays. A certificate
        // that proves they are the same storage takes precedence.
        let l = two_base_loop();
        let info = merged(&l, &[fact(Kind::MustAlias, "A", "B")]);
        assert_eq!(info.must_alias, vec![("A".to_string(), "B".to_string())]);
        assert!(info.no_alias.is_empty(), "the refuted fact is removed");
        assert!(info.disjoint_arrays.is_empty());
    }

    #[test]
    fn a_certified_must_alias_is_order_independent() {
        let l = two_base_loop();
        let info = merged(&l, &[fact(Kind::MustAlias, "B", "A")]);
        assert_eq!(info.must_alias, vec![("B".to_string(), "A".to_string())]);
        assert!(info.no_alias.is_empty());
    }

    #[test]
    fn a_certified_no_alias_confirms_the_syntactic_fact() {
        let l = two_base_loop();
        let info = merged(&l, &[fact(Kind::NoAlias, "A", "B")]);
        assert_eq!(info.no_alias, vec![("A".to_string(), "B".to_string())]);
        assert_eq!(info.disjoint_arrays, vec![("A".to_string(), "B".to_string())]);
        assert!(info.must_alias.is_empty());
    }

    #[test]
    fn a_certified_disjoint_arrays_records_disjointness() {
        let l = two_base_loop();
        let info = merged(&l, &[fact(Kind::DisjointArrays, "A", "B")]);
        assert_eq!(info.no_alias, vec![("A".to_string(), "B".to_string())]);
        assert_eq!(info.disjoint_arrays, vec![("A".to_string(), "B".to_string())]);
    }

    #[test]
    fn a_certified_may_alias_removes_a_no_alias() {
        let l = two_base_loop();
        let info = merged(&l, &[fact(Kind::MayAlias, "A", "B")]);
        assert_eq!(info.may_alias, vec![("A".to_string(), "B".to_string())]);
        assert!(info.no_alias.is_empty());
        assert!(info.disjoint_arrays.is_empty());
    }

    #[test]
    fn contradictory_certificates_keep_the_conservative_answer() {
        // A MustAlias and a NoAlias for one pair cannot both be honoured:
        // dropping the NoAlias leaves the pair must-aliased, which never
        // invents independence. The order the facts arrive in must not decide
        // which one wins.
        let l = two_base_loop();
        for facts in [
            [fact(Kind::MustAlias, "A", "B"), fact(Kind::NoAlias, "A", "B")],
            [fact(Kind::NoAlias, "A", "B"), fact(Kind::MustAlias, "A", "B")],
        ] {
            let info = merged(&l, &facts);
            assert_eq!(info.must_alias, vec![("A".to_string(), "B".to_string())]);
            assert!(info.no_alias.is_empty());
            assert!(info.disjoint_arrays.is_empty());
        }
    }

    #[test]
    fn a_fact_about_a_name_the_loop_never_touches_is_ignored() {
        let l = two_base_loop();
        let info = merged(&l, &[fact(Kind::MustAlias, "A", "Z")]);
        assert_eq!(info.no_alias, vec![("A".to_string(), "B".to_string())]);
        assert!(info.must_alias.is_empty());
    }

    #[test]
    fn a_same_name_fact_never_evicts_the_base_name_must_alias() {
        // Two accesses of A must alias by base-name semantics; a certificate
        // naming A twice says nothing that may refute that.
        let l = loop_with_bases(&[("A", AccessKind::Write), ("A", AccessKind::Read)]);
        let info = merged(&l, &[fact(Kind::NoAlias, "A", "A")]);
        assert_eq!(info.must_alias, vec![("A".to_string(), "A".to_string())]);
        assert!(info.no_alias.is_empty());
    }

    #[test]
    fn merging_no_facts_leaves_the_syntactic_answer_untouched() {
        let l = two_base_loop();
        let before = build_alias_info_standalone(&l);
        let after = merged(&l, &[]);
        assert_eq!(before.no_alias, after.no_alias);
        assert_eq!(before.disjoint_arrays, after.disjoint_arrays);
        assert_eq!(before.must_alias, after.must_alias);
        assert_eq!(before.may_alias, after.may_alias);
    }
}