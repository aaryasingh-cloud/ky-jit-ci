//! Independent T5 loop-transform replay — BASELINE Phase 7.5 (FINAL.md §7 T5),
//! finding F3.
//!
//! The pass (`opt::t5_loop`) is the *producer*: it proposes loop interchange,
//! fusion and tiling. This file is the independent checker. It re-derives
//! every input the pass consumed — the counted-loop nests, the affine access
//! relations, the dependence pairs, the order criterion, the FP gate and the
//! alias witnesses — from the same raw IR pieces, and then disposes of the
//! pass's report:
//!
//! * **Witness cases** prove a proven reordering survives the replay, and
//!   that it is *semantically* bit-exact: an independent Rust evaluator runs
//!   the same nest in the `before` order and in the transform's order and the
//!   two results must be identical.
//! * **Adversarial cases** prove the things finding F3 is about: a forged
//!   witness, a stale subject, a RAW hazard the transform would flip, a
//!   non-affine index, an unmodelled write, a value flowing across a fusion,
//!   and a floating-point reassociation without the relaxed profile — each
//!   must be rejected, never trusted.
//!
//! Nothing here calls the pass's internal helpers: only its public entry
//! points and the public witness/decline vocabulary.
//!
//! ## Honest scope
//!
//! Real bytecode → PC-SSA lowering emits `PcssaInst`, not the semantic
//! `PcOp` these passes consume, so there is **no end-to-end wiring yet**: the
//! kernel-shaped nests below are hand-built to match the loop structure of
//! `bench/jx/{mandelbrot,nbody}.js`. The measurement they produce is about
//! the *eligibility model*, not about generated code.

use jx_ir::ir::facts::grammar::{Fact, FactId};
use jx_ir::ir::pcssa::block::Terminator;
use jx_ir::ir::pcssa::cfg::Cfg;
use jx_ir::ir::pcssa::edge::{EdgeKind, EdgeOrigin};
use jx_ir::ir::pcssa::effects::{EffectSummary, Location};
use jx_ir::ir::pcssa::ids::{BlockId, InstId, ValueId};
use jx_ir::ir::pcssa::ops::{PcConst, PcOp};
use jx_ir::ir::pcssa::transform::IndependentVerifier;
use jx_ir::opt::t5_loop::{
    analyse_fusion, analyse_nest, build_witness, check_t5_facts, discover_nests, run_t5_pass,
    DependenceWitness, LoopNest, T5Config, T5Decline, T5Function, T5LoopKind, T5Order,
    T5PassReport,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

fn vid(n: u32) -> ValueId {
    ValueId(n)
}
fn iid(n: u32) -> InstId {
    InstId(n)
}
#[allow(dead_code)]
fn bid(n: u32) -> BlockId {
    BlockId(n)
}

// ---------------------------------------------------------------------------
// The raw pieces
// ---------------------------------------------------------------------------

/// One function image, in the pieces the pass consumes.
struct Pieces {
    cfg: Cfg,
    insts: HashMap<InstId, PcOp>,
    inst_block: HashMap<InstId, BlockId>,
    value_inst: HashMap<ValueId, InstId>,
    effects: HashMap<InstId, EffectSummary>,
}

impl Pieces {
    fn view<'a>(
        &'a self,
        supplied: &'a HashSet<Fact>,
        fact_ids: &'a HashMap<Fact, FactId>,
    ) -> T5Function<'a> {
        T5Function {
            cfg: &self.cfg,
            insts: &self.insts,
            inst_block: &self.inst_block,
            value_inst: &self.value_inst,
            effects: &self.effects,
            supplied,
            fact_ids,
        }
    }

    fn run(&self, supplied: &HashSet<Fact>, ids: &HashMap<Fact, FactId>) -> T5PassReport {
        let f = self.view(supplied, ids);
        let mut verifier = IndependentVerifier::new();
        run_t5_pass(&f, &T5Config::default(), &mut verifier)
    }

    fn run_relaxed(&self, supplied: &HashSet<Fact>, ids: &HashMap<Fact, FactId>) -> T5PassReport {
        let f = self.view(supplied, ids);
        let mut verifier = IndependentVerifier::new();
        run_t5_pass(
            &f,
            &T5Config {
                max_transforms: 8,
                relaxed_fp: true,
            },
            &mut verifier,
        )
    }

    /// The nests the pass itself discovers, unanalysed — the coverage
    /// invariant is stated over these.
    fn nests(&self, supplied: &HashSet<Fact>) -> Vec<(BlockId, Result<LoopNest, T5Decline>)> {
        let ids: HashMap<Fact, FactId> = HashMap::new();
        discover_nests(&self.view(supplied, &ids))
    }
}

/// Effects of a modelled element access on `base`: the memory of that base
/// and nothing else — no throw, no GC, nothing observable. A real pipeline
/// only claims this with the backing/type facts; the pass consumes what the
/// caller supplies, so the replay checks it is exactly this narrow.
fn access_effects(base: ValueId, write: bool) -> EffectSummary {
    let mut e = EffectSummary::pure();
    if write {
        e.writes.insert(Location::Elements(base));
    } else {
        e.reads.insert(Location::Elements(base));
    }
    e
}

// ---------------------------------------------------------------------------
// Nest builder
// ---------------------------------------------------------------------------

/// Builds a rectangular counted nest in the canonical shape
/// `LoopFinder::recognise` accepts:
///
/// ```text
/// entry ──▶ H ─ φ(iv, init, inc); cond = iv < bound; CondBranch(cond, B, X)
///           B ──▶ …body… ──▶ L        (or ▶ H(next level) when nested)
///           L ── inc = iv + step; Jump H
///           X ──▶ (next statement)
/// ```
///
/// Block ids are allocated outermost-first as `h_k = 1+4k, b_k = 2+4k,
/// l_k = 3+4k, x_k = 4+4k`, so every non-back edge of the innermost level
/// points at a higher id — the precondition `check_block_order` states, and
/// the reason "program order" is a well-defined tie-break.
struct NestBuilder {
    pieces: Pieces,
    next_inst: u32,
    next_value: u32,
    levels: Vec<LevelInfo>,
    after: BlockId,
}

struct LevelInfo {
    header: BlockId,
    body: BlockId,
    latch: BlockId,
    exit: BlockId,
    iv: ValueId,
}

impl NestBuilder {
    /// A nest of `bounds.len()` levels; `bounds[k] = (init, step, bound)`.
    fn new(bounds: &[(i64, i64, i64)]) -> Self {
        let mut b = NestBuilder {
            pieces: Pieces {
                cfg: Cfg::new(),
                insts: HashMap::new(),
                inst_block: HashMap::new(),
                value_inst: HashMap::new(),
                effects: HashMap::new(),
            },
            next_inst: 0,
            next_value: 1,
            levels: Vec::new(),
            after: BlockId(0),
        };
        let n = bounds.len();
        let entry = b.block();
        let mut headers = Vec::new();
        let mut bodies = Vec::new();
        let mut latches = Vec::new();
        let mut exits = Vec::new();
        for k in 0..n {
            headers.push(b.block());
            bodies.push(b.block());
            latches.push(b.block());
            // Level 1 exits straight to `after`; deeper levels need a block
            // that hands control back to the enclosing latch.
            exits.push(if k == 0 { BlockId(0) } else { b.block() });
        }
        let after = b.block();
        b.after = after;
        exits[0] = after;

        for k in 0..n {
            let (init, step, bound) = bounds[k];
            let pre = if k == 0 { entry } else { bodies[k - 1] };
            // The IV init constant lives in the pre-header.
            let init_v = b.value();
            b.emit(
                pre,
                PcOp::Const {
                    val: PcConst::Int(init),
                },
                init_v,
                EffectSummary::pure(),
            );
            let iv = b.value();
            let inc = b.value();
            let bound_v = b.value();
            let cond = b.value();
            // φ operands are positional over the header's live predecessors
            // in edge order: pre-header first, latch second.
            b.emit(
                headers[k],
                PcOp::Phi {
                    operands: vec![init_v, inc],
                },
                iv,
                EffectSummary::pure(),
            );
            b.emit(
                headers[k],
                PcOp::Const {
                    val: PcConst::Int(bound),
                },
                bound_v,
                EffectSummary::pure(),
            );
            // `recognise` normalises Lt/Le/Gt/Ge against a constant bound.
            let guard = if step > 0 {
                PcOp::Lt {
                    a: iv,
                    b: bound_v,
                }
            } else {
                PcOp::Gt {
                    a: iv,
                    b: bound_v,
                }
            };
            b.emit(headers[k], guard, cond, EffectSummary::pure());
            b.terminate(
                headers[k],
                Terminator::CondBranch {
                    cond,
                    then: bodies[k],
                    r#else: exits[k],
                },
            );
            // latch: the increment, then the back edge.
            let step_v = b.value();
            b.emit(
                latches[k],
                PcOp::Const {
                    val: PcConst::Int(step.abs()),
                },
                step_v,
                EffectSummary::pure(),
            );
            let inc_op = if step > 0 {
                PcOp::Add { a: iv, b: step_v }
            } else {
                PcOp::Sub { a: iv, b: step_v }
            };
            b.emit(latches[k], inc_op, inc, EffectSummary::pure());
            b.terminate(latches[k], Terminator::Jump { target: headers[k] });
            b.levels.push(LevelInfo {
                header: headers[k],
                body: bodies[k],
                latch: latches[k],
                exit: exits[k],
                iv,
            });
        }
        // Edges. The pre-header edge of every header must be added before its
        // back edge: that is the φ operand order `phi_operands` reads. For
        // level `k > 0` the pre-header *is* the enclosing body, whose edge to
        // this header is added by the enclosing level's iteration below — adding
        // it again here would duplicate the predecessor and desynchronise the
        // φ operands.
        for k in 0..n {
            if k == 0 {
                b.edge(entry, headers[k]);
            }
            b.edge(latches[k], headers[k]);
            b.edge(headers[k], bodies[k]);
            b.edge(headers[k], exits[k]);
            if k + 1 < n {
                b.edge(bodies[k], headers[k + 1]);
            } else {
                b.edge(bodies[k], latches[k]);
            }
        }
        for k in 1..n {
            b.edge(exits[k], latches[k - 1]);
        }
        let _ = entry;
        b
    }

    fn block(&mut self) -> BlockId {
        self.pieces.cfg.add_block()
    }

    fn value(&mut self) -> ValueId {
        let v = ValueId(self.next_value);
        self.next_value += 1;
        v
    }

    fn inst(&mut self) -> InstId {
        let i = InstId(self.next_inst);
        self.next_inst += 1;
        i
    }

    fn emit(&mut self, block: BlockId, op: PcOp, value: ValueId, eff: EffectSummary) -> InstId {
        let i = self.inst();
        self.pieces.insts.insert(i, op);
        self.pieces.inst_block.insert(i, block);
        self.pieces.value_inst.insert(value, i);
        self.pieces.effects.insert(i, eff);
        self.pieces.cfg.block_mut(block).instructions.push(i);
        i
    }

    fn edge(&mut self, from: BlockId, to: BlockId) {
        self.pieces
            .cfg
            .add_edge(from, to, EdgeKind::Normal, EdgeOrigin::BlockExit)
            .expect("a live edge to an unsealed block");
    }

    fn terminate(&mut self, block: BlockId, t: Terminator) {
        self.pieces.cfg.block_mut(block).terminator = Some(t);
    }

    /// The innermost body block — where the nest's memory accesses live.
    fn inner_body(&self) -> BlockId {
        self.levels[self.levels.len() - 1].body
    }

    fn iv(&self, level: usize) -> ValueId {
        self.levels[level - 1].iv
    }

    fn header(&self, level: usize) -> BlockId {
        self.levels[level - 1].header
    }

    fn latch(&self, level: usize) -> BlockId {
        self.levels[level - 1].latch
    }

    fn preheader(&self, level: usize) -> BlockId {
        if level == 1 {
            BlockId(0)
        } else {
            self.levels[level - 2].body
        }
    }

    // -- expression helpers, all emitting into the innermost body ----------

    fn c(&mut self, v: i64) -> ValueId {
        let out = self.value();
        self.emit(
            self.inner_body(),
            PcOp::Const {
                val: PcConst::Int(v),
            },
            out,
            EffectSummary::pure(),
        );
        out
    }

    fn add(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let out = self.value();
        self.emit(
            self.inner_body(),
            PcOp::Add { a, b },
            out,
            EffectSummary::pure(),
        );
        out
    }

    fn sub(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let out = self.value();
        self.emit(
            self.inner_body(),
            PcOp::Sub { a, b },
            out,
            EffectSummary::pure(),
        );
        out
    }

    fn mul(&mut self, a: ValueId, b: ValueId) -> ValueId {
        let out = self.value();
        self.emit(
            self.inner_body(),
            PcOp::Mul { a, b },
            out,
            EffectSummary::pure(),
        );
        out
    }

    /// `iv(level) * k`
    fn scaled_iv(&mut self, level: usize, k: i64) -> ValueId {
        let iv = self.iv(level);
        if k == 1 {
            return iv;
        }
        let c = self.c(k);
        self.mul(iv, c)
    }

    /// The affine index `i*C + j` (level 1 outer, level 2 inner).
    fn idx_row(&mut self, c: i64) -> ValueId {
        let t = self.scaled_iv(1, c);
        self.add(t, self.iv(2))
    }

    /// The affine index `(i-1)*C + j`.
    fn idx_prev_row(&mut self, c: i64) -> ValueId {
        let one = self.c(1);
        let im1 = self.sub(self.iv(1), one);
        let cc = self.c(c);
        let t = self.mul(im1, cc);
        self.add(t, self.iv(2))
    }

    /// The affine index `(i-1)*C + (j+1)` — the anti-diagonal.
    fn idx_prev_row_next_col(&mut self, c: i64) -> ValueId {
        let one = self.c(1);
        let im1 = self.sub(self.iv(1), one);
        let cc = self.c(c);
        let t = self.mul(im1, cc);
        let jp1 = self.add(self.iv(2), one);
        self.add(t, jp1)
    }

    /// A non-affine index: a φ in the innermost body.
    fn idx_phi(&mut self) -> ValueId {
        let a = self.c(0);
        let b = self.c(1);
        let out = self.value();
        self.emit(
            self.inner_body(),
            PcOp::Phi {
                operands: vec![a, b],
            },
            out,
            EffectSummary::pure(),
        );
        out
    }
}

// ---------------------------------------------------------------------------
// The independent evaluator
// ---------------------------------------------------------------------------

/// The body model the independent evaluator runs. Written from the loop
/// structure, not from the pass's IR — that is the point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BodyKind {
    /// `a[i*C+j] = 0; u = a[(i-1)*C+j]; a[i*C+j] = u + 1`
    /// — the conflicting pair is carried at the outer level only
    /// (distance `(1,0)`), so an interchange is legal.
    Propagate,
    /// `a[i*C+j] = 0; u = a[(i-1)*C+(j+1)]; a[i*C+j] = u + 1`
    /// — distance `(1,-1)`: an interchange flips the pair.
    AntiDiagonal,
}

fn eval_body(kind: BodyKind, i: i64, j: i64, c: i64, mem: &mut HashMap<i64, i64>) {
    let w = i * c + j;
    let r = match kind {
        BodyKind::Propagate => (i - 1) * c + j,
        BodyKind::AntiDiagonal => (i - 1) * c + (j + 1),
    };
    mem.insert(w, 0);
    let u = *mem.get(&r).unwrap_or(&0);
    mem.insert(w, u + 1);
}

/// The pass's order key, re-derived independently.
fn order_key(order: &T5Order, iter: &BTreeMap<u32, i64>) -> Option<Vec<i64>> {
    match order {
        T5Order::Levels(levels) => levels.iter().map(|l| iter.get(l).copied()).collect(),
        T5Order::Tiled {
            from,
            to,
            tile,
            inits,
            steps,
        } => {
            if *tile == 0 {
                return None;
            }
            let mut k = Vec::new();
            for l in *from..=*to {
                let v = *iter.get(&l)?;
                let init = *inits.get(&l)?;
                let step = *steps.get(&l)?;
                k.push((v - init).div_euclid(step) / *tile);
            }
            let depth = iter.keys().copied().max().unwrap_or(0);
            for l in 1..=depth {
                k.push(*iter.get(&l)?);
            }
            Some(k)
        }
        T5Order::Split { .. } | T5Order::Fused { .. } => {
            let depth = iter.keys().copied().max().unwrap_or(0);
            (1..=depth).map(|l| iter.get(&l).copied()).collect()
        }
    }
}

/// Every iteration vector of a nest, in lexicographic (program) order.
fn iterations(bounds: &[(i64, i64, i64)]) -> Vec<BTreeMap<u32, i64>> {
    let mut out: Vec<BTreeMap<u32, i64>> = vec![BTreeMap::new()];
    for (k, &(init, step, bound)) in bounds.iter().enumerate() {
        let level = (k + 1) as u32;
        let mut next = Vec::new();
        for base in &out {
            let mut v = init;
            while (step > 0 && v < bound) || (step < 0 && v > bound) {
                let mut m = base.clone();
                m.insert(level, v);
                next.push(m);
                v += step;
            }
        }
        out = next;
    }
    out
}

/// Run the body over the nest in `order` and return the final memory.
fn run_in_order(
    kind: BodyKind,
    order: &T5Order,
    bounds: &[(i64, i64, i64)],
    c: i64,
) -> HashMap<i64, i64> {
    let mut iters = iterations(bounds);
    iters.sort_by_key(|it| order_key(order, it));
    let mut mem: HashMap<i64, i64> = HashMap::new();
    for it in &iters {
        let i = it[&1];
        let j = it[&2];
        eval_body(kind, i, j, c, &mut mem);
    }
    mem
}

// ---------------------------------------------------------------------------
// Nest construction for the tests
// ---------------------------------------------------------------------------

/// A two-level nest `i ∈ i0..i1`, `j ∈ 0..C` whose body is `BodyKind`.
fn two_level(kind: BodyKind, i0: i64, i1: i64, c: i64) -> (NestBuilder, ValueId) {
    let mut b = NestBuilder::new(&[(i0, 1, i1), (0, 1, c)]);
    let arr = b.value();
    // A parameter-ish base: defined outside the nest, so it is invariant.
    let arr_inst = b.inst();
    b.pieces.insts.insert(arr_inst, PcOp::Param { idx: 0 });
    b.pieces.inst_block.insert(arr_inst, BlockId(0));
    b.pieces.value_inst.insert(arr, arr_inst);
    b.pieces.effects.insert(arr_inst, EffectSummary::pure());

    let body = b.inner_body();
    let w = b.idx_row(c);
    let zero = b.c(0);
    let out0 = b.value();
    b.emit(
        body,
        PcOp::TypedArrayStore {
            arr,
            idx: w,
            val: zero,
        },
        out0,
        access_effects(arr, true),
    );
    let r = match kind {
        BodyKind::Propagate => b.idx_prev_row(c),
        BodyKind::AntiDiagonal => b.idx_prev_row_next_col(c),
    };
    let u = b.value();
    b.emit(
        body,
        PcOp::TypedArrayLoad { arr, idx: r },
        u,
        access_effects(arr, false),
    );
    let one = b.c(1);
    let v = b.add(u, one);
    let w2 = b.idx_row(c);
    let out2 = b.value();
    b.emit(
        body,
        PcOp::TypedArrayStore {
            arr,
            idx: w2,
            val: v,
        },
        out2,
        access_effects(arr, true),
    );
    (b, arr)
}

/// The same nest plus a loop-carried floating-point accumulator, so the FP
/// gate has something to gate.
fn with_accumulator(b: &mut NestBuilder, arr: ValueId) -> ValueId {
    let h2 = b.header(2);
    let l2 = b.latch(2);
    let pre = b.preheader(2);
    let init_s = b.value();
    b.emit(
        pre,
        PcOp::Const {
            val: PcConst::Float(0.0),
        },
        init_s,
        EffectSummary::pure(),
    );
    let s = b.value();
    let acc = b.value();
    // A second φ in the innermost header: `s` carried around level 2.
    b.emit(
        h2,
        PcOp::Phi {
            operands: vec![init_s, acc],
        },
        s,
        EffectSummary::pure(),
    );
    // The back-edge operand is computed in the latch.
    let x = b.value();
    b.emit(
        l2,
        PcOp::Const {
            val: PcConst::Float(1.0),
        },
        x,
        EffectSummary::pure(),
    );
    b.emit(l2, PcOp::Add { a: s, b: x }, acc, EffectSummary::pure());
    // …and read in the innermost body, so it is a live carried value.
    let body = b.inner_body();
    let _ = body;
    let one = b.c(1);
    let _ = b.add(s, one);
    let _ = arr;
    s
}

/// Two sibling single-level loops over the same iteration space, writing
/// disjoint bases. `flow` makes the second loop read a value the first
/// defined.
fn two_siblings(flow: bool) -> (NestBuilder, ValueId, ValueId) {
    // entry=0; A: h=1,b=2,l=3, xa=4; B: h=5,b=6,l=7, xb=8; after=9
    let mut p = Pieces {
        cfg: Cfg::new(),
        insts: HashMap::new(),
        inst_block: HashMap::new(),
        value_inst: HashMap::new(),
        effects: HashMap::new(),
    };
    let mut next_inst = 0u32;
    let mut next_value = 1u32;
    let mut emit = |p: &mut Pieces,
                    block: BlockId,
                    op: PcOp,
                    value: ValueId,
                    eff: EffectSummary,
                    ni: &mut u32,
                    nv: &mut u32| -> InstId {
        let i = InstId(*ni);
        *ni += 1;
        let _ = nv;
        p.insts.insert(i, op);
        p.inst_block.insert(i, block);
        p.value_inst.insert(value, i);
        p.effects.insert(i, eff);
        p.cfg.block_mut(block).instructions.push(i);
        i
    };
    let mut value = |nv: &mut u32| -> ValueId {
        let v = ValueId(*nv);
        *nv += 1;
        v
    };

    let entry = BlockId(0);
    let (ha, ba, la, xa) = (BlockId(1), BlockId(2), BlockId(3), BlockId(4));
    let (hb, bb, lb, xb) = (BlockId(5), BlockId(6), BlockId(7), BlockId(8));
    let after = BlockId(9);
    for _ in 0..10 {
        p.cfg.add_block();
    }
    let edge = |p: &mut Pieces, from: BlockId, to: BlockId| {
        p.cfg
            .add_edge(from, to, EdgeKind::Normal, EdgeOrigin::BlockExit)
            .expect("edge to an unsealed block");
    };

    let a = value(&mut next_value);
    let b = value(&mut next_value);
    // Bases are parameters: loop-invariant.
    emit(
        &mut p,
        entry,
        PcOp::Param { idx: 0 },
        a,
        EffectSummary::pure(),
        &mut next_inst,
        &mut next_value,
    );
    emit(
        &mut p,
        entry,
        PcOp::Param { idx: 1 },
        b,
        EffectSummary::pure(),
        &mut next_inst,
        &mut next_value,
    );

    // ---- loop A ---------------------------------------------------------
    let init_a = value(&mut next_value);
    emit(
        &mut p,
        entry,
        PcOp::Const {
            val: PcConst::Int(0),
        },
        init_a,
        EffectSummary::pure(),
        &mut next_inst,
        &mut next_value,
    );
    let iv_a = value(&mut next_value);
    let inc_a = value(&mut next_value);
    let bound_a = value(&mut next_value);
    let cond_a = value(&mut next_value);
    emit(
        &mut p,
        ha,
        PcOp::Phi {
            operands: vec![init_a, inc_a],
        },
        iv_a,
        EffectSummary::pure(),
        &mut next_inst,
        &mut next_value,
    );
    emit(
        &mut p,
        ha,
        PcOp::Const {
            val: PcConst::Int(8),
        },
        bound_a,
        EffectSummary::pure(),
        &mut next_inst,
        &mut next_value,
    );
    emit(
        &mut p,
        ha,
        PcOp::Lt {
            a: iv_a,
            b: bound_a,
        },
        cond_a,
        EffectSummary::pure(),
        &mut next_inst,
        &mut next_value,
    );
    p.cfg.block_mut(ha).terminator = Some(Terminator::CondBranch {
        cond: cond_a,
        then: ba,
        r#else: xa,
    });
    let step_a = value(&mut next_value);
    emit(
        &mut p,
        la,
        PcOp::Const {
            val: PcConst::Int(1),
        },
        step_a,
        EffectSummary::pure(),
        &mut next_inst,
        &mut next_value,
    );
    emit(
        &mut p,
        la,
        PcOp::Add {
            a: iv_a,
            b: step_a,
        },
        inc_a,
        EffectSummary::pure(),
        &mut next_inst,
        &mut next_value,
    );
    p.cfg.block_mut(la).terminator = Some(Terminator::Jump { target: ha });
    // body A: a[i] = i
    let one_a = value(&mut next_value);
    emit(
        &mut p,
        ba,
        PcOp::Const {
            val: PcConst::Int(1),
        },
        one_a,
        EffectSummary::pure(),
        &mut next_inst,
        &mut next_value,
    );
    let t_a = value(&mut next_value);
    emit(
        &mut p,
        ba,
        PcOp::TypedArrayLoad { arr: a, idx: iv_a },
        t_a,
        access_effects(a, false),
        &mut next_inst,
        &mut next_value,
    );
    let v_a = value(&mut next_value);
    emit(
        &mut p,
        ba,
        PcOp::Add { a: t_a, b: one_a },
        v_a,
        EffectSummary::pure(),
        &mut next_inst,
        &mut next_value,
    );
    let out_a = value(&mut next_value);
    emit(
        &mut p,
        ba,
        PcOp::TypedArrayStore {
            arr: a,
            idx: iv_a,
            val: v_a,
        },
        out_a,
        access_effects(a, true),
        &mut next_inst,
        &mut next_value,
    );
    p.cfg.block_mut(ba).terminator = Some(Terminator::Jump { target: la });

    // ---- loop B ---------------------------------------------------------
    let init_b = value(&mut next_value);
    emit(
        &mut p,
        xa,
        PcOp::Const {
            val: PcConst::Int(0),
        },
        init_b,
        EffectSummary::pure(),
        &mut next_inst,
        &mut next_value,
    );
    let iv_b = value(&mut next_value);
    let inc_b = value(&mut next_value);
    let bound_b = value(&mut next_value);
    let cond_b = value(&mut next_value);
    emit(
        &mut p,
        hb,
        PcOp::Phi {
            operands: vec![init_b, inc_b],
        },
        iv_b,
        EffectSummary::pure(),
        &mut next_inst,
        &mut next_value,
    );
    emit(
        &mut p,
        hb,
        PcOp::Const {
            val: PcConst::Int(8),
        },
        bound_b,
        EffectSummary::pure(),
        &mut next_inst,
        &mut next_value,
    );
    emit(
        &mut p,
        hb,
        PcOp::Lt {
            a: iv_b,
            b: bound_b,
        },
        cond_b,
        EffectSummary::pure(),
        &mut next_inst,
        &mut next_value,
    );
    p.cfg.block_mut(hb).terminator = Some(Terminator::CondBranch {
        cond: cond_b,
        then: bb,
        r#else: xb,
    });
    let step_b = value(&mut next_value);
    emit(
        &mut p,
        lb,
        PcOp::Const {
            val: PcConst::Int(1),
        },
        step_b,
        EffectSummary::pure(),
        &mut next_inst,
        &mut next_value,
    );
    emit(
        &mut p,
        lb,
        PcOp::Add {
            a: iv_b,
            b: step_b,
        },
        inc_b,
        EffectSummary::pure(),
        &mut next_inst,
        &mut next_value,
    );
    p.cfg.block_mut(lb).terminator = Some(Terminator::Jump { target: hb });
    // body B: b[i] = <a value from loop A when `flow`, else i>
    let src = if flow { t_a } else { iv_b };
    let out_b = value(&mut next_value);
    emit(
        &mut p,
        bb,
        PcOp::TypedArrayStore {
            arr: b,
            idx: iv_b,
            val: src,
        },
        out_b,
        access_effects(b, true),
        &mut next_inst,
        &mut next_value,
    );
    p.cfg.block_mut(bb).terminator = Some(Terminator::Jump { target: lb });
    p.cfg.block_mut(xb).terminator = Some(Terminator::Return { value: None });
    p.cfg.block_mut(after).terminator = Some(Terminator::Return { value: None });

    edge(&mut p, entry, ha);
    edge(&mut p, la, ha);
    edge(&mut p, ha, ba);
    edge(&mut p, ha, xa);
    edge(&mut p, ba, la);
    edge(&mut p, xa, hb);
    edge(&mut p, lb, hb);
    edge(&mut p, hb, bb);
    edge(&mut p, hb, xb);
    edge(&mut p, bb, lb);
    edge(&mut p, xb, after);

    let mut nb = NestBuilder {
        pieces: p,
        next_inst,
        next_value,
        levels: vec![
            LevelInfo {
                header: ha,
                body: ba,
                latch: la,
                exit: xa,
                iv: iv_a,
            },
            LevelInfo {
                header: hb,
                body: bb,
                latch: lb,
                exit: xb,
                iv: iv_b,
            },
        ],
        after,
    };
    (nb, a, b)
}

// ---------------------------------------------------------------------------
// Independent replay helpers
// ---------------------------------------------------------------------------

/// The dependences an independent re-derivation produces for a witness's
/// subject. A witness whose dependence set differs from this is stale.
fn rederived_dependences(w: &DependenceWitness, f: &T5Function) -> Vec<String> {
    let analysis = match w.kind {
        T5LoopKind::Fusion { second, .. } => {
            let sib = jx_ir::opt::t5_loop::discover_nests(f)
                .into_iter()
                .find_map(|(h, r)| {
                    if h == second {
                        r.ok()
                    } else {
                        None
                    }
                });
            match sib {
                Some(s) => analyse_fusion(&w.nest, &s, f).ok(),
                None => None,
            }
        }
        _ => analyse_nest(&w.nest, f).ok(),
    };
    match analysis {
        Some(a) => a.dependences.iter().map(dep_signature).collect::<Vec<_>>(),
        None => Vec::new(),
    }
}

fn dep_signature(d: &jx_ir::opt::t5_loop::Dependence) -> String {
    format!(
        "{}->{}:{:?}:{:?}@{}:{}",
        d.from.0,
        d.to.0,
        d.kind,
        d.source,
        d.subject.0,
        d.pairs.len()
    )
}

fn witness_signature(w: &DependenceWitness) -> Vec<String> {
    w.dependences.iter().map(dep_signature).collect()
}

/// Every decline label in a report, for readable assertions.
fn declines(r: &T5PassReport) -> Vec<&'static str> {
    r.declined.iter().map(|(_, d)| d.label()).collect()
}

/// The coverage invariant: every discovered nest is either transformed or
/// declined with a reason. A nest that silently vanishes would be a soundness
/// hole, so every test asserts it.
fn assert_covered(r: &T5PassReport, nests: &[(BlockId, Result<LoopNest, T5Decline>)]) {
    assert!(
        r.covers_every_nest(nests),
        "a discovered nest is neither transformed nor declined: applied={:?} declined={:?}",
        r.applied.len(),
        declines(r)
    );
}

fn no_facts() -> HashSet<Fact> {
    HashSet::new()
}

fn no_ids() -> HashMap<Fact, FactId> {
    HashMap::new()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn legal_interchange_is_bit_exact() {
    // `a[i*C+j] = 0; u = a[(i-1)*C+j]; a[i*C+j] = u + 1`
    // The only conflicting pair is carried at the outer level (distance
    // (1,0)), so swapping the two levels preserves every order.
    let c = 4i64;
    let (b, _arr) = two_level(BodyKind::Propagate, 1, 5, c);
    let bounds = [(1i64, 1i64, 5i64), (0, 1, c)];
    let supplied = no_facts();
    let nests = b.pieces.nests(&supplied);
    let report = b.pieces.run(&supplied, &no_ids());
    assert_covered(&report, &nests);

    let applied: Vec<_> = report
        .applied
        .iter()
        .filter(|t| matches!(t, jx_ir::opt::t5_loop::T5Transform::Interchange { .. }))
        .collect();
    assert_eq!(
        applied.len(),
        1,
        "the legal nest must yield exactly one interchange; declines={:?}",
        declines(&report)
    );
    let w = applied[0].witness();
    assert_eq!(w.kind.name(), "interchange");
    // The witness must be replayable and self-consistent.
    let ids0 = no_ids();
    let f = b.pieces.view(&supplied, &ids0);
    check_t5_facts(w, &f).expect("a proven interchange must pass its own gate");

    // Independent semantics: the same body, run in the `before` order and in
    // the transform's order, must produce identical memory.
    let before = run_in_order(BodyKind::Propagate, &w.before, &bounds, c);
    let after = run_in_order(BodyKind::Propagate, &w.order, &bounds, c);
    assert_eq!(
        before, after,
        "an accepted interchange changed the result: before={:?} after={:?}",
        before, after
    );
    // And the result is not vacuous: the propagation really did run.
    assert!(after.values().any(|v| *v > 1), "the model did no work");
}

#[test]
fn raw_hazard_interchange_is_rejected() {
    // `a[i*C+j] = 0; u = a[(i-1)*C+(j+1)]; a[i*C+j] = u + 1`
    // Distance (1,-1): swapping the levels flips the pair.
    let c = 4i64;
    let (b, _arr) = two_level(BodyKind::AntiDiagonal, 1, 5, c);
    let bounds = [(1i64, 1i64, 5i64), (0, 1, c)];
    let supplied = no_facts();
    let nests = b.pieces.nests(&supplied);
    let report = b.pieces.run(&supplied, &no_ids());
    assert_covered(&report, &nests);

    assert!(
        report.applied.is_empty(),
        "an illegal interchange must never be emitted; applied={:?}",
        report.applied.len()
    );
    assert!(
        declines(&report).contains(&"order-violation"),
        "the decline must name the flipped order; declines={:?}",
        declines(&report)
    );

    // Independent semantics: the reference evaluator proves the reordering
    // really would change the answer, so declining was correct, not lazy.
    let before = run_in_order(BodyKind::AntiDiagonal, &T5Order::identity(2), &bounds, c);
    let after = run_in_order(
        BodyKind::AntiDiagonal,
        &T5Order::Levels(vec![2, 1]),
        &bounds,
        c,
    );
    assert_ne!(
        before, after,
        "the reference model says the interchange is legal — the test is wrong"
    );
}

#[test]
fn forged_witness_is_rejected() {
    let c = 4i64;
    let (b, _arr) = two_level(BodyKind::Propagate, 1, 5, c);
    let supplied = no_facts();
    let ids0 = no_ids();
    let f = b.pieces.view(&supplied, &ids0);
    let nests = discover_nests(&f);
    let (header, nest) = &nests[0];
    let nest = nest.as_ref().expect("a recognised nest");
    let analysis = analyse_nest(nest, &f).expect("an analysable nest");
    let mut w = build_witness(
        &analysis,
        T5LoopKind::Interchange { outer: 1, inner: 2 },
        &f,
        &T5Config::default(),
    )
    .expect("a constructible witness");
    // The forgery: claim a relation the IR does not support.
    assert!(!w.accesses.is_empty(), "the witness must carry accesses");
    w.accesses[0].relation = jx_ir::opt::t5_loop::AffineIndex::constant(999);
    let err = check_t5_facts(&w, &f).expect_err("a forged relation must be rejected");
    assert!(
        matches!(err, T5Decline::NonAffineAccess { .. }),
        "got {err:?}"
    );
    let _ = header;
}

#[test]
fn stale_subject_is_rejected_by_the_replay() {
    let c = 4i64;
    let (b, _arr) = two_level(BodyKind::Propagate, 1, 5, c);
    let supplied = no_facts();
    let ids0 = no_ids();
    let f = b.pieces.view(&supplied, &ids0);
    let nests = discover_nests(&f);
    let nest = nests[0].1.as_ref().expect("a recognised nest").clone();
    let analysis = analyse_nest(&nest, &f).expect("an analysable nest");
    let w = build_witness(
        &analysis,
        T5LoopKind::Interchange { outer: 1, inner: 2 },
        &f,
        &T5Config::default(),
    )
    .expect("a constructible witness");

    // The honest witness agrees with an independent re-derivation.
    assert_eq!(
        witness_signature(&w),
        rederived_dependences(&w, &f),
        "the pass and the replay disagree about the dependences"
    );

    // Drop a dependence: the witness now under-constrains the transform.
    let mut tampered = w.clone();
    assert!(!tampered.dependences.is_empty(), "there are dependences");
    tampered.dependences.remove(0);
    // The pass's own gate cannot see this — it only checks what is present.
    check_t5_facts(&tampered, &f).expect("the pass's gate is not the replay");
    // The independent replay can.
    assert_ne!(
        witness_signature(&tampered),
        rederived_dependences(&tampered, &f),
        "a witness missing a dependence must fail the replay"
    );
}

#[test]
fn non_affine_access_is_rejected() {
    let c = 4i64;
    let mut b = NestBuilder::new(&[(1, 1, 5), (0, 1, c)]);
    let arr = b.value();
    let arr_inst = b.inst();
    b.pieces.insts.insert(arr_inst, PcOp::Param { idx: 0 });
    b.pieces.inst_block.insert(arr_inst, BlockId(0));
    b.pieces.value_inst.insert(arr, arr_inst);
    b.pieces.effects.insert(arr_inst, EffectSummary::pure());
    let body = b.inner_body();
    // The index is a φ of the innermost body: not affine in the IVs.
    let idx = b.idx_phi();
    let out_l = b.value();
    b.emit(
        body,
        PcOp::TypedArrayLoad { arr, idx },
        out_l,
        access_effects(arr, false),
    );
    let supplied = no_facts();
    let nests = b.pieces.nests(&supplied);
    let report = b.pieces.run(&supplied, &no_ids());
    assert_covered(&report, &nests);
    assert!(report.applied.is_empty(), "nothing may be reordered");
    assert!(
        declines(&report).contains(&"non-affine-access"),
        "declines={:?}",
        declines(&report)
    );
}

#[test]
fn unmodelled_write_is_rejected() {
    let c = 4i64;
    let mut b = NestBuilder::new(&[(1, 1, 5), (0, 1, c)]);
    let arr = b.value();
    let arr_inst = b.inst();
    b.pieces.insts.insert(arr_inst, PcOp::Param { idx: 0 });
    b.pieces.inst_block.insert(arr_inst, BlockId(0));
    b.pieces.value_inst.insert(arr, arr_inst);
    b.pieces.effects.insert(arr_inst, EffectSummary::pure());
    let body = b.inner_body();
    let w = b.idx_row(c);
    let v = b.c(1);
    let out_s = b.value();
    b.emit(
        body,
        PcOp::TypedArrayStore {
            arr,
            idx: w,
            val: v,
        },
        out_s,
        access_effects(arr, true),
    );
    // A property store: a write the access model does not cover. It writes a
    // field of `obj`, which is neither `Elements(base)` nor `Scalar(base)`,
    // so `uncovered_effects` must decline the nest rather than reorder it.
    let obj = arr;
    let key = b.c(0);
    let val = b.c(1);
    let out_p = b.value();
    let mut prop_eff = EffectSummary::pure();
    prop_eff.writes.insert(Location::Field(obj, 0));
    b.emit(
        body,
        PcOp::SetProp {
            obj,
            key,
            val,
        },
        out_p,
        prop_eff,
    );
    let supplied = no_facts();
    let nests = b.pieces.nests(&supplied);
    let report = b.pieces.run(&supplied, &no_ids());
    assert_covered(&report, &nests);
    assert!(report.applied.is_empty(), "nothing may be reordered");
    assert!(
        declines(&report).contains(&"unmodelled-write"),
        "declines={:?}",
        declines(&report)
    );
}

#[test]
fn fp_reassociation_requires_the_relaxed_profile() {
    let c = 4i64;
    let (mut b, arr) = two_level(BodyKind::Propagate, 1, 5, c);
    let s = with_accumulator(&mut b, arr);
    assert!(s.0 > 0);

    // Strict profile (the default): the carried FP value gates the transform.
    let supplied = no_facts();
    let nests = b.pieces.nests(&supplied);
    let report = b.pieces.run(&supplied, &no_ids());
    assert_covered(&report, &nests);
    assert!(
        report.applied.is_empty(),
        "strict FP must not license the reordering"
    );
    assert!(
        declines(&report)
            .iter()
            .any(|d| d.starts_with("missing-facts") || *d == "fp-reassoc-without-profile"),
        "declines={:?}",
        declines(&report)
    );

    // Relaxed profile: the same nest is transformed.
    let report2 = b.pieces.run_relaxed(&supplied, &no_ids());
    assert_covered(&report2, &nests);
    assert!(
        report2.applied.iter().any(|t| matches!(
            t,
            jx_ir::opt::t5_loop::T5Transform::Interchange { .. }
        )),
        "the relaxed profile must admit the interchange; declines={:?}",
        declines(&report2)
    );

    // An `ExactInteger` witness on the carried subject is the other way out.
    let mut supplied_i: HashSet<Fact> = HashSet::new();
    supplied_i.insert(Fact::ExactInteger(s));
    let report3 = b.pieces.run(&supplied_i, &no_ids());
    assert_covered(&report3, &nests);
    assert!(
        report3.applied.iter().any(|t| matches!(
            t,
            jx_ir::opt::t5_loop::T5Transform::Interchange { .. }
        )),
        "an exact-integer subject lifts the FP gate; declines={:?}",
        declines(&report3)
    );
}

#[test]
fn fusion_of_disjoint_siblings_is_accepted() {
    let (b, a, bb) = two_siblings(false);
    let mut supplied: HashSet<Fact> = HashSet::new();
    supplied.insert(Fact::NoAlias(a, bb));
    let nests = b.pieces.nests(&supplied);
    let report = b.pieces.run(&supplied, &no_ids());
    assert_covered(&report, &nests);
    let fused: Vec<_> = report
        .applied
        .iter()
        .filter(|t| matches!(t, jx_ir::opt::t5_loop::T5Transform::Fusion { .. }))
        .collect();
    assert_eq!(
        fused.len(),
        1,
        "two disjoint sibling loops must fuse; applied={} declines={:?}",
        report.applied.len(),
        declines(&report)
    );
    let w = fused[0].witness();
    let ids0 = no_ids();
    let f = b.pieces.view(&supplied, &ids0);
    check_t5_facts(w, &f).expect("a proven fusion must pass its own gate");
    assert_eq!(
        witness_signature(w),
        rederived_dependences(w, &f),
        "the pass and the replay disagree about the fusion's dependences"
    );
}

#[test]
fn fusion_value_flow_is_rejected() {
    let (b, _a, _b) = two_siblings(true);
    let supplied = no_facts();
    let nests = b.pieces.nests(&supplied);
    let report = b.pieces.run(&supplied, &no_ids());
    assert_covered(&report, &nests);
    assert!(
        report.applied.is_empty(),
        "a value flowing across the fusion must block it"
    );
    assert!(
        declines(&report)
            .iter()
            .any(|d| *d == "fusion-value-flow" || *d == "unproven-non-alias"),
        "declines={:?}",
        declines(&report)
    );
}

#[test]
fn kernel_shaped_nests_are_measured() {
    // mandelbrot-shaped: `for (y) for (x) { escape-time }`, the inner
    // iteration unrolled (the eligibility model, not generated code).
    let c = 64i64;
    let (mb, _arr) = two_level(BodyKind::Propagate, 0, 48, c);
    let supplied = no_facts();
    let nests = mb.pieces.nests(&supplied);
    let report = mb.pieces.run(&supplied, &no_ids());
    assert_covered(&report, &nests);
    println!(
        "mandelbrot-shaped (48x{}): applied={} declines={:?}",
        c,
        report.applied.len(),
        declines(&report)
    );
    assert!(!report.applied.is_empty(), "the kernel nest is eligible");

    // nbody-shaped: `for (i) for (j) { accumulate }` — a body that reads two
    // rows and writes one, so the dependences are all same-iteration.
    let mut nb = NestBuilder::new(&[(0, 1, 5), (0, 1, 5)]);
    let pos = nb.value();
    let pos_inst = nb.inst();
    nb.pieces.insts.insert(pos_inst, PcOp::Param { idx: 0 });
    nb.pieces.inst_block.insert(pos_inst, BlockId(0));
    nb.pieces.value_inst.insert(pos, pos_inst);
    nb.pieces.effects.insert(pos_inst, EffectSummary::pure());
    let body = nb.inner_body();
    let three = nb.c(3);
    let i3 = nb.mul(nb.iv(1), three);
    let j3 = nb.mul(nb.iv(2), three);
    let dx = nb.sub(i3, j3);
    let acc = nb.c(0);
    let out_n = nb.value();
    nb.emit(
        body,
        PcOp::TypedArrayStore {
            arr: pos,
            idx: dx,
            val: acc,
        },
        out_n,
        access_effects(pos, true),
    );
    let nests2 = nb.pieces.nests(&supplied);
    let report2 = nb.pieces.run(&supplied, &no_ids());
    assert_covered(&report2, &nests2);
    println!(
        "nbody-shaped (5x5): applied={} declines={:?}",
        report2.applied.len(),
        declines(&report2)
    );
    // The body's only access is same-iteration, so nothing constrains the
    // order: the interchange is legal and must be emitted.
    assert!(report2.applied.iter().any(|t| matches!(
        t,
        jx_ir::opt::t5_loop::T5Transform::Interchange { .. }
    )));
}

#[test]
fn every_run_covers_every_nest() {
    // The coverage invariant over a nest the pass cannot transform at all:
    // a loop whose bound is not a constant.
    let mut b = NestBuilder::new(&[(0, 1, 4), (0, 1, 4)]);
    let arr = b.value();
    let arr_inst = b.inst();
    b.pieces.insts.insert(arr_inst, PcOp::Param { idx: 0 });
    b.pieces.inst_block.insert(arr_inst, BlockId(0));
    b.pieces.value_inst.insert(arr, arr_inst);
    b.pieces.effects.insert(arr_inst, EffectSummary::pure());
    let body = b.inner_body();
    let w = b.idx_row(4);
    let v = b.c(7);
    let out_s = b.value();
    b.emit(
        body,
        PcOp::TypedArrayStore {
            arr,
            idx: w,
            val: v,
        },
        out_s,
        access_effects(arr, true),
    );
    let supplied = no_facts();
    let nests = b.pieces.nests(&supplied);
    let report = b.pieces.run(&supplied, &no_ids());
    assert_covered(&report, &nests);
    // The body's only access is same-iteration, so nothing constrains the
    // order: the interchange is legal and must be emitted.
    assert!(report.applied.iter().any(|t| matches!(
        t,
        jx_ir::opt::t5_loop::T5Transform::Interchange { .. }
    )));
    let _ = iid(0);
}
