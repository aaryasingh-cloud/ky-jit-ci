//! PC-SSA control-flow graph container — Phase A1.8–A1.10
//! (pc_ssa.md Document 1 §2, Build Checklist Phase 1, erratum B).
//!
//! The CFG owns every `Block` and every `Edge`. All mutation goes through this
//! API — no consumer may mutate the CFG behind PC-SSA's back (erratum B).
//!
//! STRICT SEALING POLICY (erratum B, implemented exactly):
//! - A block may receive new predecessors ONLY while unsealed.
//! - Sealing means the predecessor set is final.
//! - Adding a predecessor to a sealed block returns
//!   `Err(CfgError::EdgeToSealedBlock)` unless the caller first invokes
//!   `reconstruct_ssa()` (full rebuild; Phase 2+ replaces the reset with the
//!   `writeVariable`/`readVariableRecursive` repair protocol).
//! - Removing an edge retires its `EdgeId` permanently AND marks the target
//!   block's φ-nodes dirty (dependent analyses are invalidated).
//! - Parallel edges (same source/target/kind) are allowed and always receive
//!   distinct `EdgeId`s.
//!
//! All queries iterate live edges only (retired slots are `None` and skipped).
//! Internally everything is index-based (`Vec` slots keyed by the stable IDs) —
//! no raw pointers are ever handed out, so CFG mutation during iteration can
//! never dangle.

use super::block::Block;
use super::edge::{Edge, EdgeKind, EdgeOrigin};
use super::ids::{BlockId, EdgeId, PhiId};

/// The CFG: blocks + edges with a permanent EdgeId retirement list.
pub struct Cfg {
    blocks: Vec<Block>,
    edges: Vec<Option<Edge>>,      // None = retired EdgeId (slot kept so IDs stay dense)
    next_edge_id: u32,
    retired_edge_ids: Vec<EdgeId>, // permanent retirement list — never reused
    dirty_phis: Vec<PhiId>,        // φ-nodes invalidated by edge removal
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CfgError {
    /// CORRECTION B: adding a predecessor to a sealed block is rejected unless
    /// the caller invokes `reconstruct_ssa()` (full rebuild).
    EdgeToSealedBlock,
    /// The EdgeId was retired by `remove_edge`; it is never reused.
    EdgeIdRetired,
    BlockNotFound,
    EdgeNotFound,
    /// Same source/target/kind already has an edge. NOTE: parallel edges are
    /// ALLOWED — `add_edge` never returns this; it is returned only by queries
    /// that ask for a unique edge. Distinct parallel edges get distinct EdgeIds.
    ParallelEdgeExists,
}

impl Cfg {
    pub fn new() -> Self {
        Self {
            blocks: Vec::new(),
            edges: Vec::new(),
            next_edge_id: 0,
            retired_edge_ids: Vec::new(),
            dirty_phis: Vec::new(),
        }
    }

    /// Allocate a fresh, unsealed, unfilled block.
    pub fn add_block(&mut self) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(Block::new(id));
        id
    }

    /// Add a live edge. Rejects unknown blocks (`BlockNotFound`) and any edge
    /// whose TARGET is sealed (`EdgeToSealedBlock`, CORRECTION B). Parallel
    /// edges are permitted and get distinct EdgeIds.
    pub fn add_edge(
        &mut self,
        source: BlockId,
        target: BlockId,
        kind: EdgeKind,
        origin: EdgeOrigin,
    ) -> Result<EdgeId, CfgError> {
        if source.0 as usize >= self.blocks.len() || target.0 as usize >= self.blocks.len() {
            return Err(CfgError::BlockNotFound);
        }
        // STRICT SEALING POLICY (CORRECTION B): a block may receive new
        // predecessors only while unsealed. Sealing means the predecessor set
        // is final; unsealing after φ completion does NOT restore SSA state,
        // so the only sanctioned recovery is reconstruct_ssa() (full rebuild).
        if self.blocks[target.0 as usize].sealed {
            return Err(CfgError::EdgeToSealedBlock);
        }
        let id = EdgeId(self.next_edge_id);
        self.next_edge_id += 1;
        self.edges.push(Some(Edge { id, source, target, kind, origin }));
        debug_assert_eq!(self.edges.len() as u32, id.0 + 1);
        Ok(id)
    }

    /// Retire an edge permanently. The EdgeId is never reused; the target
    /// block's φ-nodes are marked dirty (dependent analyses invalidated).
    pub fn remove_edge(&mut self, edge: EdgeId) -> Result<(), CfgError> {
        match self.edges.get(edge.0 as usize) {
            Some(Some(e)) => {
                let target = e.target;
                self.edges[edge.0 as usize] = None;
                self.retired_edge_ids.push(edge);
                // Mark affected φ-nodes dirty (erratum B: removing an edge must
                // update affected φ-nodes and invalidate dependent analyses).
                if let Some(block) = self.blocks.get(target.0 as usize) {
                    for phi in &block.phi_list {
                        self.dirty_phis.push(*phi);
                    }
                }
                Ok(())
            }
            Some(None) => Err(CfgError::EdgeIdRetired),
            None => Err(CfgError::EdgeNotFound),
        }
    }

    /// Live edge lookup — retired EdgeIds return `None`.
    pub fn edge(&self, id: EdgeId) -> Option<&Edge> {
        self.edges.get(id.0 as usize).and_then(|e| e.as_ref())
    }

    /// `true` if the EdgeId was retired by `remove_edge` (permanent).
    pub fn is_edge_retired(&self, id: EdgeId) -> bool {
        matches!(self.edges.get(id.0 as usize), Some(None))
            || self.retired_edge_ids.contains(&id)
    }

    /// The permanent retirement list (test/inspection access).
    pub fn retired_edges(&self) -> &[EdgeId] {
        &self.retired_edge_ids
    }

    pub fn block(&self, id: BlockId) -> &Block {
        &self.blocks[id.0 as usize]
    }

    pub fn block_mut(&mut self, id: BlockId) -> &mut Block {
        &mut self.blocks[id.0 as usize]
    }

    /// Live incoming edges of `block` (retired slots skipped).
    pub fn predecessors(&self, block: BlockId) -> impl Iterator<Item = EdgeId> + '_ {
        self.edges.iter().enumerate().filter_map(move |(i, e)| match e {
            Some(e) if e.target == block => Some(EdgeId(i as u32)),
            _ => None,
        })
    }

    /// Live outgoing edges of `block` (retired slots skipped).
    pub fn successors(&self, block: BlockId) -> impl Iterator<Item = EdgeId> + '_ {
        self.edges.iter().enumerate().filter_map(move |(i, e)| match e {
            Some(e) if e.source == block => Some(EdgeId(i as u32)),
            _ => None,
        })
    }

    /// All live edges as `(EdgeId, &Edge)`.
    pub fn live_edges(&self) -> impl Iterator<Item = (EdgeId, &Edge)> + '_ {
        self.edges.iter().enumerate().filter_map(|(i, e)| match e {
            Some(e) => Some((EdgeId(i as u32), e)),
            None => None,
        })
    }

    /// Seal a block: its predecessor set becomes final (erratum B).
    pub fn seal_block(&mut self, id: BlockId) -> Result<(), CfgError> {
        match self.blocks.get_mut(id.0 as usize) {
            None => Err(CfgError::BlockNotFound),
            Some(b) => {
                b.sealed = true;
                Ok(())
            }
        }
    }

    pub fn is_sealed(&self, id: BlockId) -> bool {
        self.blocks.get(id.0 as usize).map_or(false, |b| b.sealed)
    }

    /// CORRECTION B escape hatch: the only way to add a predecessor to a
    /// sealed block is a full SSA reconstruction. Phase A1 carries no SSA
    /// state yet, so this re-opens all predecessor sets and clears the
    /// dirty-φ list; EdgeIds are NEVER un-retired. Phase 2+ replaces the
    /// reset with the real repair protocol (`writeVariable` /
    /// `readVariableRecursive`), which rebuilds φ state in place.
    pub fn reconstruct_ssa(&mut self) {
        for b in &mut self.blocks {
            b.sealed = false;
        }
        self.dirty_phis.clear();
    }

    /// φ-nodes marked dirty by `remove_edge` (consumed by dependent analyses).
    pub fn dirty_phis(&self) -> &[PhiId] {
        &self.dirty_phis
    }

    pub fn clear_dirty_phis(&mut self) {
        self.dirty_phis.clear();
    }

    /// Query for an existing parallel edge (same source/target/kind). Parallel
    /// edges are allowed with distinct EdgeIds; this returns the first match.
    pub fn find_parallel_edge(
        &self,
        source: BlockId,
        target: BlockId,
        kind: EdgeKind,
    ) -> Option<EdgeId> {
        self.live_edges()
            .find(|(_, e)| e.source == source && e.target == target && e.kind == kind)
            .map(|(id, _)| id)
    }

    pub fn block_count(&self) -> u32 {
        self.blocks.len() as u32
    }

    pub fn live_edge_count(&self) -> usize {
        self.edges.iter().filter(|e| e.is_some()).count()
    }
}

impl Default for Cfg {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::pcssa::edge::TransferPhase;
    use crate::ir::pcssa::ids::InstId;

    /// Deterministic PRNG (xorshift64) — no external crates, byte-identical
    /// across runs (§4 rule 7).
    struct XorShift(u64);

    impl XorShift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u32) -> u32 {
            (self.next() % n as u64) as u32
        }
    }

    /// A1.10 #1 — add/remove 10,000 edges; verify no EdgeId reuse.
    #[test]
    fn adversarial_10k_edges_no_id_reuse() {
        let mut cfg = Cfg::new();
        let a = cfg.add_block();
        let b = cfg.add_block();
        let mut live = Vec::new();
        let mut removed = Vec::new();
        for i in 0..10_000u32 {
            let e = cfg
                .add_edge(a, b, EdgeKind::Normal, EdgeOrigin::BlockExit)
                .unwrap();
            assert!(!cfg.is_edge_retired(e));
            if i % 2 == 0 {
                live.push(e);
            } else {
                cfg.remove_edge(e).unwrap();
                removed.push(e);
            }
        }
        // Every removed id is retired, edge() is None, and it is in the retired list.
        for &e in &removed {
            assert!(cfg.is_edge_retired(e));
            assert!(cfg.edge(e).is_none());
            assert!(cfg.retired_edges().contains(&e));
        }
        for &e in &live {
            assert!(!cfg.is_edge_retired(e));
            assert!(cfg.edge(e).is_some());
        }
        // 10,000 more edges: every new id must be fresh (never in the retired list).
        let retired_snapshot = cfg.retired_edges().to_vec();
        for _ in 0..10_000 {
            let e = cfg
                .add_edge(a, b, EdgeKind::Normal, EdgeOrigin::BlockExit)
                .unwrap();
            assert!(!retired_snapshot.contains(&e));
            assert!(!cfg.is_edge_retired(e));
        }
        // Removing an already-retired id → EdgeIdRetired, never Ok, never reuse.
        assert_eq!(cfg.remove_edge(removed[0]), Err(CfgError::EdgeIdRetired));
        assert_eq!(cfg.live_edge_count(), live.len() + 10_000);
    }

    /// A1.10 #2 — parallel edges (same source→target, same or different kind)
    /// get distinct EdgeIds.
    #[test]
    fn parallel_edges_get_distinct_edge_ids() {
        let mut cfg = Cfg::new();
        let a = cfg.add_block();
        let b = cfg.add_block();
        let e1 = cfg
            .add_edge(a, b, EdgeKind::Normal, EdgeOrigin::BlockExit)
            .unwrap();
        // Same source/target/kind — allowed, distinct EdgeId.
        let e2 = cfg
            .add_edge(a, b, EdgeKind::Normal, EdgeOrigin::BlockExit)
            .unwrap();
        // Same endpoints, different kind — also a distinct parallel edge.
        let e3 = cfg
            .add_edge(
                a,
                b,
                EdgeKind::Exceptional,
                EdgeOrigin::Instruction {
                    inst: InstId(7),
                    phase: TransferPhase::ExceptionalCompletion,
                },
            )
            .unwrap();
        assert_ne!(e1, e2);
        assert_ne!(e1, e3);
        assert_ne!(e2, e3);
        assert_eq!(cfg.successors(a).count(), 3);
        assert_eq!(cfg.predecessors(b).count(), 3);
        assert_eq!(cfg.find_parallel_edge(a, b, EdgeKind::Normal), Some(e1));
        // Removing one parallel edge leaves the others live.
        cfg.remove_edge(e1).unwrap();
        assert!(cfg.is_edge_retired(e1));
        assert!(cfg.edge(e2).is_some());
        assert!(cfg.edge(e3).is_some());
        assert_eq!(cfg.predecessors(b).count(), 2);
    }

    /// A1.10 #3 — mutate the CFG "during" iteration: all handles are Copy
    /// index types (EdgeId), never raw pointers, so mutation cannot dangle.
    #[test]
    fn mutation_during_iteration_uses_indices_not_pointers() {
        let mut cfg = Cfg::new();
        let a = cfg.add_block();
        let b = cfg.add_block();
        let c = cfg.add_block();
        for _ in 0..100 {
            cfg.add_edge(a, b, EdgeKind::Normal, EdgeOrigin::BlockExit)
                .unwrap();
        }
        cfg.add_edge(b, c, EdgeKind::Normal, EdgeOrigin::BlockExit)
            .unwrap();
        // Collect owned EdgeIds first (the iterator borrows &self, so the
        // safe pattern is: collect Copy ids, drop the iterator, then mutate).
        let preds: Vec<EdgeId> = cfg.predecessors(b).collect();
        assert_eq!(preds.len(), 100);
        for &e in &preds {
            cfg.remove_edge(e).unwrap();
        }
        // After mutation every collected id is retired and edge() is None —
        // no dangling reference is possible because only indices were held.
        assert_eq!(cfg.predecessors(b).count(), 0);
        assert_eq!(cfg.successors(a).count(), 0);
        assert_eq!(cfg.successors(b).count(), 1); // b→c still live
        for &e in &preds {
            assert!(cfg.is_edge_retired(e));
            assert!(cfg.edge(e).is_none());
        }
        // Iterators skip retired slots: live_edges sees only b→c.
        let live: Vec<EdgeId> = cfg.live_edges().map(|(id, _)| id).collect();
        assert_eq!(live.len(), 1);
    }

    /// A1.10 #4 — adding an edge to a sealed block → Err(EdgeToSealedBlock)
    /// until reconstruct_ssa() (CORRECTION B).
    #[test]
    fn edge_to_sealed_block_rejected_until_reconstruction() {
        let mut cfg = Cfg::new();
        let a = cfg.add_block();
        let b = cfg.add_block();
        cfg.add_edge(a, b, EdgeKind::Normal, EdgeOrigin::BlockExit)
            .unwrap();
        cfg.seal_block(b).unwrap();
        assert!(cfg.is_sealed(b));
        assert!(!cfg.is_sealed(a));
        let c = cfg.add_block();
        // New predecessor into sealed b → rejected.
        assert_eq!(
            cfg.add_edge(c, b, EdgeKind::Normal, EdgeOrigin::BlockExit),
            Err(CfgError::EdgeToSealedBlock)
        );
        // Outgoing edge from b is fine (sealing constrains predecessors only).
        assert!(cfg
            .add_edge(b, c, EdgeKind::Normal, EdgeOrigin::BlockExit)
            .is_ok());
        // Full reconstruction re-opens the predecessor set.
        cfg.reconstruct_ssa();
        assert!(!cfg.is_sealed(b));
        assert!(cfg
            .add_edge(c, b, EdgeKind::Normal, EdgeOrigin::BlockExit)
            .is_ok());
        assert_eq!(cfg.predecessors(b).count(), 2);
        // Sealing a nonexistent block → BlockNotFound.
        assert_eq!(cfg.seal_block(BlockId(999)), Err(CfgError::BlockNotFound));
    }

    /// A1.10 #5 — remove edge: EdgeId lands in the permanent retired list,
    /// edge() returns None, re-removal → EdgeIdRetired, target φs marked dirty.
    #[test]
    fn removed_edge_id_retired_permanently_and_phis_dirtied() {
        let mut cfg = Cfg::new();
        let a = cfg.add_block();
        let b = cfg.add_block();
        // Attach two φ-nodes to b so removal has something to dirty.
        cfg.block_mut(b).phi_list.push(PhiId(0));
        cfg.block_mut(b).phi_list.push(PhiId(1));
        let e = cfg
            .add_edge(a, b, EdgeKind::Normal, EdgeOrigin::BlockExit)
            .unwrap();
        assert!(cfg.edge(e).is_some());
        cfg.remove_edge(e).unwrap();
        assert!(cfg.is_edge_retired(e));
        assert!(cfg.edge(e).is_none());
        assert!(cfg.retired_edges().contains(&e));
        // φ-nodes of the target block were marked dirty.
        assert_eq!(cfg.dirty_phis(), &[PhiId(0), PhiId(1)]);
        cfg.clear_dirty_phis();
        assert!(cfg.dirty_phis().is_empty());
        // Re-removal → EdgeIdRetired (never EdgeNotFound, never Ok).
        assert_eq!(cfg.remove_edge(e), Err(CfgError::EdgeIdRetired));
        // Never-issued id → EdgeNotFound.
        assert_eq!(cfg.remove_edge(EdgeId(4242)), Err(CfgError::EdgeNotFound));
        // Bogus blocks on add_edge → BlockNotFound.
        assert_eq!(
            cfg.add_edge(BlockId(77), b, EdgeKind::Normal, EdgeOrigin::BlockExit),
            Err(CfgError::BlockNotFound)
        );
        assert_eq!(
            cfg.add_edge(a, BlockId(88), EdgeKind::Normal, EdgeOrigin::BlockExit),
            Err(CfgError::BlockNotFound)
        );
    }

    /// A1.10 #6 — 1000 blocks with random edges: predecessor/successor
    /// symmetry holds before and after random removals.
    #[test]
    fn thousand_blocks_random_edges_pred_succ_symmetric() {
        let mut cfg = Cfg::new();
        let n = 1000u32;
        let mut blocks = Vec::with_capacity(n as usize);
        for _ in 0..n {
            blocks.push(cfg.add_block());
        }
        assert_eq!(cfg.block_count(), n);
        let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
        let mut live = Vec::new();
        for _ in 0..5_000 {
            let s = blocks[rng.below(n) as usize];
            let t = blocks[rng.below(n) as usize];
            let kind = if rng.below(2) == 0 {
                EdgeKind::Normal
            } else {
                EdgeKind::Exceptional
            };
            let e = cfg.add_edge(s, t, kind, EdgeOrigin::BlockExit).unwrap();
            live.push(e);
        }
        assert_eq!(cfg.live_edge_count(), 5_000);
        // Symmetry: every live edge appears in successors(source) and
        // predecessors(target).
        for &e in &live {
            let edge = cfg.edge(e).unwrap();
            assert!(cfg.successors(edge.source).any(|x| x == e));
            assert!(cfg.predecessors(edge.target).any(|x| x == e));
        }
        let succ_total: usize = (0..n).map(|i| cfg.successors(BlockId(i)).count()).sum();
        let pred_total: usize = (0..n).map(|i| cfg.predecessors(BlockId(i)).count()).sum();
        assert_eq!(succ_total, live.len());
        assert_eq!(pred_total, live.len());
        // Remove every other edge; symmetry must hold for the survivors.
        for (i, &e) in live.iter().enumerate() {
            if i % 2 == 0 {
                cfg.remove_edge(e).unwrap();
            }
        }
        for (i, &e) in live.iter().enumerate() {
            if i % 2 == 1 {
                let edge = cfg.edge(e).unwrap();
                assert!(cfg.successors(edge.source).any(|x| x == e));
                assert!(cfg.predecessors(edge.target).any(|x| x == e));
            } else {
                assert!(cfg.is_edge_retired(e));
                assert!(cfg.edge(e).is_none());
            }
        }
        assert_eq!(cfg.live_edge_count(), 2_500);
        assert_eq!(cfg.retired_edges().len(), 2_500);
    }
}
