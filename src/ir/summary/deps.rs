//! Transitive dependency hashes — F6 correction: package compatibility is
//! decided by *per-variant build deps* (content hashes), never by
//! process-local identities. `compute_transitive_deps` walks the call graph
//! and returns the sorted, deduplicated set of summary hashes a function
//! transitively depends on; two packages are compatible iff these sets match.

use super::serialize::FunctionSummary;
use super::serialize::serialize_summary;
use crate::ir::facts::grammar::FuncId;
use std::collections::{HashMap, HashSet};

/// Call-graph over function summaries: nodes are summaries, edges are
/// direct call targets.
#[derive(Debug, Clone, Default)]
pub struct DependencyGraph {
    pub nodes: HashMap<FuncId, FunctionSummary>,
    pub edges: HashMap<FuncId, Vec<FuncId>>,
}

/// Content hash of one function's summary (blake3, domain-separated).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DependencyHash(pub [u8; 32]);

/// Hash of a summary over all fields EXCEPT `summary_hash` itself, so the
/// hash is self-consistent when stored back into the summary.
pub fn compute_summary_hash(summary: &FunctionSummary) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"jx-summary-v1");
    // Hash all fields except summary_hash itself
    hasher.update(&serialize_summary(&FunctionSummary {
        summary_hash: [0u8; 32],
        ..summary.clone()
    }));
    hasher.finalize().into()
}

/// All summary hashes reachable from `func_id` (inclusive), sorted and
/// deduplicated. Cycle-safe: each node is visited once.
pub fn compute_transitive_deps(graph: &DependencyGraph, func_id: FuncId) -> Vec<DependencyHash> {
    let mut visited = HashSet::new();
    let mut result = Vec::new();
    let mut stack = vec![func_id];

    while let Some(fid) = stack.pop() {
        if !visited.insert(fid) {
            continue;
        }
        if let Some(node) = graph.nodes.get(&fid) {
            result.push(DependencyHash(node.summary_hash));
        }
        if let Some(deps) = graph.edges.get(&fid) {
            for dep in deps {
                stack.push(*dep);
            }
        }
    }

    result.sort();
    result.dedup();
    result
}

impl DependencyGraph {
    /// A deterministic view of the call graph: every edge list sorted and
    /// deduplicated, keyed in id order.
    ///
    /// The graph itself is a `HashMap` because producers build it
    /// incrementally, but *no hash derived from it may depend on `HashMap`
    /// iteration order* — two builds of the same program must produce the same
    /// bytes. Anything built on this view is byte-identical across processes.
    pub fn deterministic_edges(&self) -> std::collections::BTreeMap<FuncId, std::collections::BTreeSet<FuncId>> {
        let mut out: std::collections::BTreeMap<FuncId, std::collections::BTreeSet<FuncId>> =
            std::collections::BTreeMap::new();
        for (f, callees) in &self.edges {
            let set: std::collections::BTreeSet<FuncId> = callees.iter().copied().collect();
            out.insert(*f, set);
        }
        // A node with no recorded edge still exists as a node.
        for f in self.nodes.keys() {
            out.entry(*f).or_default();
        }
        out
    }

    /// Nodes in deterministic id order.
    pub fn sorted_nodes(&self) -> Vec<(FuncId, &FunctionSummary)> {
        let mut v: Vec<(FuncId, &FunctionSummary)> =
            self.nodes.iter().map(|(f, s)| (*f, s)).collect();
        v.sort_by_key(|(f, _)| f.0);
        v
    }

    /// Build the canonical [`SummaryPackage`] from this graph.
    ///
    /// `extras_of` supplies the artifact-level extras (call-graph edges are
    /// taken from the graph itself, so the package cannot disagree with the
    /// summaries it carries). The result is deterministic regardless of the
    /// order the graph was built in.
    pub fn to_package(
        &self,
        extras_of: impl Fn(FuncId, &FunctionSummary) -> super::canonical::SummaryExtras,
    ) -> super::transitive::SummaryPackage {
        use super::canonical::SummaryRecord;
        let mut pkg = super::transitive::SummaryPackage::new();
        for (f, summary) in self.sorted_nodes() {
            let mut extras = extras_of(f, summary);
            // The graph's edges are authoritative for the call graph.
            let from_graph: Vec<FuncId> = self
                .edges
                .get(&f)
                .map(|c| {
                    let mut c = c.clone();
                    c.sort_by_key(|x| x.0);
                    c.dedup();
                    c
                })
                .unwrap_or_default();
            if !from_graph.is_empty() {
                extras.callees = from_graph;
            }
            let mut rec = SummaryRecord::from_summary(summary, &extras);
            rec.canonicalize();
            rec.seal();
            pkg.insert(rec);
        }
        pkg
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::types::Type;
    use crate::ir::pcssa::effects::EffectSummary;

    fn make_summary(id: u32, hash: u8) -> FunctionSummary {
        FunctionSummary {
            func_id: FuncId(id),
            name: format!("f{}", id),
            param_types: vec![],
            return_type: Type::I32 { range: None },
            effects: EffectSummary::pure(),
            facts: vec![],
            bytecode_hash: [0u8; 32],
            summary_hash: [hash; 32],
        }
    }

    #[test]
    fn test_dependency_hash() {
        let mut graph = DependencyGraph::default();
        graph.nodes.insert(FuncId(1), make_summary(1, 1));
        graph.nodes.insert(FuncId(2), make_summary(2, 2));
        graph.nodes.insert(FuncId(3), make_summary(3, 3));
        graph.edges.insert(FuncId(1), vec![FuncId(2)]);
        graph.edges.insert(FuncId(2), vec![FuncId(3)]);
        graph.edges.insert(FuncId(3), vec![FuncId(1)]); // cycle

        let deps = compute_transitive_deps(&graph, FuncId(1));
        assert_eq!(deps.len(), 3); // all three, cycle-safe
    }

    #[test]
    fn test_summary_hash_ignores_summary_hash_field() {
        let mut a = make_summary(1, 0xAA);
        let b = make_summary(1, 0xBB);
        a.summary_hash = [0u8; 32];
        assert_eq!(compute_summary_hash(&a), compute_summary_hash(&b));
        // ...but differs when real content differs
        let mut c = make_summary(2, 0xAA);
        c.summary_hash = [0u8; 32];
        assert_ne!(compute_summary_hash(&a), compute_summary_hash(&c));
    }

    #[test]
    fn test_transitive_deps_missing_node() {
        let graph = DependencyGraph::default();
        // Unknown root: no nodes, no panic.
        assert!(compute_transitive_deps(&graph, FuncId(99)).is_empty());
    }
}
