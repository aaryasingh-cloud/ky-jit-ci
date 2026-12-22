// JX-VM predecoded dispatch: the hot/cold split of the decode record.
//
// `src/vm/bytecode.rs` stores each predecoded instruction as a 16-byte HOT
// prefix (`DecodedHot`: op, dst, a, aux) plus the `b` operand in a parallel
// COLD array (`DecodedArena::bs`). The dispatch loop in
// `Interpreter::decoded_epoch` reads that split instead of the reassembled
// 20-byte `DecodedInstr`, so that its four hot fields stay in registers
// (two 8-byte loads) instead of being spilled to the stack as a 20-byte
// aggregate.
//
// These tests pin that the split is LOSSLESS and EXACT — the same mapping
// `DecodedFunction::decode_one` defines is observable through both halves —
// because the dispatch loop's every arm now reads operands from the split:
//   * `hot_at(i)` must answer op/dst/a/aux for instruction `i`;
//   * `b_at(i)` must answer the `b` operand for the SAME instruction `i`
//     (the two arrays are parallel, so a cross-wire would be silent);
//   * `instr(i)` must still reassemble the full five-field record;
//   * the branch-target encoding the epoch consumes (`dst` = absolute flat
//     start, `b` = block length, `aux` = block id) must be written into the
//     split, not into the discarded 20-byte form.

use jx_ir::reference::interpreter::Value;
use jx_ir::vm::bytecode::{
    Block, BytecodeFunction, Constant, DecodedArena, DecodedFunction, DecodedHot, DecodedInstr,
};
use jx_ir::vm::opcodes::{Instr, Opcode, Reg};
use jx_ir::vm::source::run_source;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn fn_with(blocks: Vec<Vec<Instr>>, register_count: u32) -> BytecodeFunction {
    BytecodeFunction {
        name: "<main>".into(),
        param_count: 0,
        register_count,
        constants: vec![Constant::Int(7), Constant::Str("k".into())],
        blocks: blocks.into_iter().map(|instrs| Block { instrs }).collect(),
        handlers: vec![],
        markers: vec![],
        src_map: vec![],
    }
}

/// Every operand shape the decoder maps, with DISTINCT canary values in each
/// slot so that any permutation between the hot and cold halves is observable.
fn operand_shape_fixture() -> BytecodeFunction {
    fn_with(
        vec![vec![
            Instr::Undef { dst: 11 },                     // dst only
            Instr::Mov { dst: 12, src: 21 },              // dst + a
            Instr::GetElem { dst: 13, arr: 22, idx: 32 }, // dst + a + b
            Instr::Bool { dst: 14, val: true },           // dst + aux
            Instr::Jcc { cond: 41, target: 1 },           // a + aux
            Instr::SetElem { arr: 42, idx: 43, val: 44 }, // a + b + aux (no dst)
            Instr::SuperMethodCall {
                dst: 51,
                key: 52,
                args: 53,
                home: Some(54),
            }, // dst + a + b + aux
            Instr::IteratorClose {
                iter: 61,
                throwing: 62,
                done: None,
            }, // absent Option<Reg> -> u32::MAX
        ]],
        64,
    )
}

fn flat_count(f: &BytecodeFunction) -> u32 {
    f.blocks.iter().map(|b| b.instrs.len() as u32).sum()
}

// ---------------------------------------------------------------------------
// The record layout the dispatch loop relies on
// ---------------------------------------------------------------------------

#[test]
fn hot_record_is_sixteen_bytes() {
    // The whole point of the split: the hot prefix is exactly 16 bytes, so the
    // fetch is two 8-byte loads that fit in registers, and four hot records
    // share a cache line. If a future field makes this larger the dispatch
    // loop's two-load fetch silently stops being two loads.
    assert_eq!(std::mem::size_of::<DecodedHot>(), 16);
    assert!(std::mem::size_of::<DecodedHot>() < std::mem::size_of::<DecodedInstr>());
}

#[test]
fn hot_record_fields_round_trip() {
    let h = DecodedHot::new(Opcode::Add, 9, 8, 0xdead_beef);
    assert_eq!(h.op, Opcode::Add);
    assert_eq!(h.dst, 9);
    assert_eq!(h.a, 8);
    assert_eq!(h.aux, 0xdead_beef);
    // `with_b` is the composition rule `instr` applies, so a change to either
    // side shows up here rather than as a silent field swap.
    let d = h.with_b(7);
    assert_eq!(
        d,
        DecodedInstr { op: Opcode::Add, dst: 9, a: 8, b: 7, aux: 0xdead_beef }
    );
}

// ---------------------------------------------------------------------------
// The split is lossless: it reproduces `decode_one`'s mapping exactly
// ---------------------------------------------------------------------------

#[test]
fn split_reproduces_the_whole_record_decode() {
    // Differential against the legacy whole-record decoder: for every
    // instruction that does not carry the branch-target encoding,
    // `arena.instr(..)` must equal what `DecodedFunction::build` produced —
    // i.e. the two halves describe the same instruction in the same slots.
    // The three control-flow opcodes are compared against the documented
    // branch encoding instead (absolute flat start in `dst`, block length in
    // `b`), which `DecodedFunction::build` does not perform.
    let f = operand_shape_fixture();
    let mut arena = DecodedArena::default();
    let entry = arena.entry_for(&f, true).expect("fixture decodes");
    let legacy = DecodedFunction::build(&f).expect("legacy decode");
    assert_eq!(entry.len as usize, legacy.instrs.len());
    assert_eq!(arena.instrs.len(), entry.len as usize);
    assert_eq!(arena.bs.len(), entry.len as usize);

    // Block starts, recomputed independently of the arena: cumulative
    // instruction counts, terminated by the total.
    let mut block_starts: Vec<u32> = Vec::new();
    let mut running = 0u32;
    for block in &f.blocks {
        block_starts.push(running);
        running += block.instrs.len() as u32;
    }
    block_starts.push(running);

    for i in 0..entry.len {
        let hot = arena.hot_at(i).expect("hot record in range");
        let cold = arena.b_at(i);
        let whole = legacy.instrs[i as usize];
        // The branch encoding, recomputed from the fixture's block table:
        // `dst` becomes the target block's absolute flat start and `b` its
        // length; an out-of-range target keeps the `u32::MAX` sentinel and
        // leaves `b` at its decoded value.
        let expected = if matches!(whole.op, Opcode::Jmp | Opcode::LoopPoll | Opcode::Jcc) {
            let target = whole.aux as usize;
            match (block_starts.get(target), block_starts.get(target + 1)) {
                (Some(&base), Some(&end)) => DecodedInstr {
                    dst: entry.start + base,
                    b: end - base,
                    ..whole
                },
                _ => DecodedInstr { dst: u32::MAX, ..whole },
            }
        } else {
            whole
        };
        let reassembled = arena.instr(i).expect("record in range");
        // Hot half carries op/dst/a/aux ...
        assert_eq!((hot.op, hot.dst, hot.a, hot.aux), (expected.op, expected.dst, expected.a, expected.aux), "hot half at {i}");
        // ... the cold half carries `b`, and `instr` is their composition.
        assert_eq!(cold, expected.b, "cold half at {i}");
        assert_eq!(reassembled, expected, "reassembly at {i}");
    }
}

#[test]
fn split_does_not_permute_operands() {
    // Canary values: each slot holds a different number, and the absent
    // `Option<Reg>` maps to `u32::MAX`, so any hot/cold cross-wire — or any
    // field shift produced by a layout change — changes an assertion.
    let f = operand_shape_fixture();
    let mut arena = DecodedArena::default();
    arena.entry_for(&f, false).expect("decodes");
    let at = |i: u32| arena.instr(i).expect("in range");

    assert_eq!(at(0).op, Opcode::Undef);
    assert_eq!((at(0).dst, at(0).a, at(0).b, at(0).aux), (11, 0, 0, 0));

    assert_eq!(at(1).op, Opcode::Mov);
    assert_eq!((at(1).dst, at(1).a, at(1).b, at(1).aux), (12, 21, 0, 0));

    assert_eq!(at(2).op, Opcode::GetElem);
    assert_eq!((at(2).dst, at(2).a, at(2).b, at(2).aux), (13, 22, 32, 0));

    assert_eq!(at(3).op, Opcode::Bool);
    assert_eq!((at(3).dst, at(3).aux), (14, 1));

    // Jcc's `a` is the condition register; `aux` is the (unencoded) block id.
    assert_eq!(at(4).op, Opcode::Jcc);
    assert_eq!((at(4).a, at(4).aux), (41, 1));

    assert_eq!(at(5).op, Opcode::SetElem);
    assert_eq!((at(5).dst, at(5).a, at(5).b, at(5).aux), (0, 42, 43, 44));

    // all four slots occupied, all distinct
    assert_eq!(at(6).op, Opcode::SuperMethodCall);
    assert_eq!((at(6).dst, at(6).a, at(6).b, at(6).aux), (51, 52, 53, 54));

    assert_eq!(at(7).op, Opcode::IteratorClose);
    assert_eq!((at(7).a, at(7).b, at(7).aux), (61, 62, u32::MAX));
    // ... and the sentinel survives the split unchanged.
    assert_eq!(arena.hot_at(7).expect("hot").aux, u32::MAX);
    assert_eq!(arena.b_at(7), 62);
}

#[test]
fn cold_b_operand_is_parallel_to_the_hot_records() {
    // The epoch indexes `bs` at the SAME flat index as `instrs`, with no
    // bounds check of its own. So the two arrays must always be exactly as
    // long as each other — including across the empty-function path, which
    // appends nothing and must truncate nothing either.
    let f = operand_shape_fixture();
    let empty = fn_with(Vec::<Vec<Instr>>::new(), 1);
    let empty_block = fn_with(vec![Vec::<Instr>::new()], 1);

    let mut arena = DecodedArena::default();
    let first = arena.entry_for(&f, true).expect("decodes");
    let before_instrs = arena.instrs.len();
    let before_bs = arena.bs.len();
    assert_eq!(
        arena.entry_for(&empty, true),
        None,
        "an empty function still decodes to None"
    );
    assert_eq!(
        arena.entry_for(&empty_block, true),
        None,
        "a function with no instructions still decodes to None"
    );
    assert_eq!(arena.instrs.len(), before_instrs, "nothing appended");
    assert_eq!(arena.bs.len(), before_bs, "cold array unchanged");
    // The sites sidecar is truncated the same way, so `sites` and `bs` cannot
    // drift relative to `instrs` either.
    assert_eq!(arena.sites.len(), arena.instrs.len());

    let second = arena.entry_for(&f, false).expect("decodes again");
    assert_eq!(arena.instrs.len(), before_instrs + first.len as usize);
    assert_eq!(arena.bs.len(), arena.instrs.len());
    // Appends are pure: the second copy lands at its own offset and the first
    // copy's operands are untouched by the branch-encoding pass.
    for i in 0..first.len {
        assert_eq!(
            arena.instr(i),
            arena.instr(second.start + i),
            "copy at {i} must match"
        );
        assert_eq!(arena.b_at(i), arena.b_at(second.start + i));
        assert_eq!(
            arena.instrs[i as usize],
            arena.instrs[(second.start + i) as usize],
            "hot copy at {i} must match"
        );
    }
}

#[test]
fn valid_flat_matches_the_hot_records() {
    let f = operand_shape_fixture();
    let mut arena = DecodedArena::default();
    let entry = arena.entry_for(&f, false).expect("decodes");
    for i in 0..entry.len {
        assert!(arena.valid_flat(i), "{i} is decoded");
        assert!(arena.hot_at(i).is_some(), "{i} has a hot record");
    }
    assert!(!arena.valid_flat(entry.len));
    assert!(arena.hot_at(entry.len).is_none());
    assert!(!arena.valid_flat(u32::MAX));
}

// ---------------------------------------------------------------------------
// The branch-target encoding the epoch consumes
// ---------------------------------------------------------------------------

#[test]
fn control_flow_encoding_survives_the_split() {
    // The epoch's Jmp/LoopPoll/Jcc arms do not look a block up: they read the
    // precomputed target span straight out of the record — absolute flat start
    // in `dst`, block length in `b`, block id in `aux`. `valid_flat`/`b_at`
    // must therefore be served by the array halves that were rewritten.
    let f = fn_with(
        vec![
            vec![
                Instr::Jcc { cond: 0, target: 1 }, // 0: a=0, aux=1
                Instr::Jmp { target: 2 },          // 1: aux=2
                Instr::Mov { dst: 1, src: 0 },     // 2
            ],
            vec![Instr::LoopPoll { target: 0 }, Instr::Jmp { target: 2 }], // 3, 4
            vec![Instr::Ret { val: 0 }],                                     // 5
        ],
        4,
    );
    let mut arena = DecodedArena::default();
    let entry = arena.entry_for(&f, false).expect("decodes");
    assert_eq!(entry.start, 0);
    assert_eq!(entry.len, flat_count(&f));
    let at = |i: u32| arena.instr(i).expect("in range");

    // block starts: 0 -> flat 0, 1 -> flat 3, 2 -> flat 5
    assert_eq!(arena.blocks[entry.bstart as usize], 0);
    assert_eq!(arena.blocks[entry.bstart as usize + 1], 3);
    assert_eq!(arena.blocks[entry.bstart as usize + 2], 5);
    assert_eq!(arena.blocks[entry.bstart as usize + 3], 6);

    // Jcc -> block 1: flat 3, two instructions.
    assert_eq!(at(0).op, Opcode::Jcc);
    assert_eq!(at(0).aux, 1, "block id stays in aux");
    assert_eq!(arena.hot_at(0).expect("hot").aux, 1);
    assert_eq!(at(0).dst, 3, "absolute flat start lands in dst (hot half)");
    assert_eq!(arena.b_at(0), 2, "block length lands in b (cold half)");

    // Jmp -> block 2: flat 5, one instruction.
    assert_eq!(at(1).op, Opcode::Jmp);
    assert_eq!((at(1).dst, at(1).b, at(1).aux), (5, 1, 2));

    // LoopPoll -> block 0: flat 0, three instructions.
    assert_eq!(at(3).op, Opcode::LoopPoll);
    assert_eq!((at(3).dst, at(3).b, at(3).aux), (0, 3, 0));

    // Jmp -> block 2 again.
    assert_eq!(at(4).op, Opcode::Jmp);
    assert_eq!((at(4).dst, at(4).b, at(4).aux), (5, 1, 2));

    // A non-branch instruction keeps its own operands: the encoding pass must
    // not touch anything else.
    assert_eq!((at(2).dst, at(2).a), (1, 0));
    assert_eq!(arena.b_at(2), 0);
}

#[test]
fn control_flow_encoding_moves_with_the_arena_offset() {
    // Second function in the arena: the encoded flat start is absolute, so the
    // same block id must encode a larger offset. This is what the append-only
    // arena means by "an existing entry is never moved".
    let f = fn_with(
        vec![vec![Instr::Jmp { target: 0 }, Instr::Ret { val: 0 }]],
        1,
    );
    let mut arena = DecodedArena::default();
    let first = arena.entry_for(&f, false).expect("first");
    let second = arena.entry_for(&f, false).expect("second");
    assert_eq!(first.start, 0);
    assert_eq!(second.start, first.len);
    assert_eq!(arena.bs.len(), arena.instrs.len());

    for (name, entry) in [("first", first), ("second", second)] {
        let jmp = arena.instr(entry.start).expect("in range");
        assert_eq!(jmp.op, Opcode::Jmp, "{name}");
        assert_eq!(jmp.dst, entry.start, "{name}: absolute flat start");
        assert_eq!(arena.b_at(entry.start), 2, "{name}: block length");
        assert_eq!(arena.hot_at(entry.start).expect("hot").aux, 0, "{name}: block id");
    }
}

#[test]
fn invalid_branch_target_gets_the_sentinel() {
    // A target outside the function must keep the epoch on the canonical error
    // path (`dst = u32::MAX`) instead of silently jumping somewhere.
    let f = fn_with(
        vec![vec![Instr::Jmp { target: 7 }, Instr::Ret { val: 0 }]],
        1,
    );
    let mut arena = DecodedArena::default();
    let entry = arena.entry_for(&f, false).expect("decodes");
    let jmp = arena.instr(entry.start).expect("in range");
    assert_eq!(jmp.op, Opcode::Jmp);
    assert_eq!(jmp.dst, u32::MAX, "invalid target sentinel");
    assert_eq!(arena.b_at(entry.start), 0, "no block length was encoded");
}

// ---------------------------------------------------------------------------
// End-to-end: the split feeds the dispatch loop
// ---------------------------------------------------------------------------

#[test]
fn dispatch_reads_the_split_and_stays_exact() {
    // One program whose inline arms between them read op, dst, a, b and aux
    // out of the split record, with distinct expected values per arm. A
    // single mis-decoded slot — a hot/cold cross-wire, a permuted field, or a
    // branch encoded into the wrong half — changes a result.
    let v = run_source(
        "let o = { n: 1 }; \
         function seven() { return 7; } \
         let acc = 0; \
         o.n = 3; \
         acc += o.n; \
         if (o.n === 3) { acc += 10; } else { acc += 100; } \
         let flag = !false; \
         if (flag) { acc += 1000; } \
         let s = 0; \
         for (let i = 0; i < 4; i = i + 1) { s = s + i; } \
         let u = undefined; let nl = null; \
         let z = (u === undefined && nl === null) ? 10000 : 20000; \
         let c = seven; \
         return acc + s + z + c();",
    )
    .expect("program must run");
    // acc = 3 + 10 = 13, + 1000 = 1013; s = 0+1+2+3 = 6; z = 10000; c() = 7
    assert!(matches!(v, Value::Int(11026)), "expected 11026, got {v:?}");
}

#[test]
fn dispatch_reads_the_cold_b_operand_end_to_end() {
    // Binary opcodes read `b` from the cold array, so this exercises the
    // parallel index rather than the hot window alone.
    let v = run_source(
        "let total = 0; \
         for (let i = 1; i < 6; i = i + 1) { total = total + i * 3 - 1; } \
         return total;",
    )
    .expect("program must run");
    // sum over i=1..5 of (3i - 1) = (3+6+9+12+15) - 5 = 40
    assert!(matches!(v, Value::Int(40)), "expected 40, got {v:?}");
}

#[test]
fn dispatch_taken_branches_use_the_encoded_span() {
    // Taken and not-taken branches, nested loops and a backedge: every one of
    // them consumes the precomputed target span (dst + b) the encoding pass
    // writes into the split.
    let v = run_source(
        "let count = 0; \
         for (let i = 0; i < 3; i = i + 1) { \
           for (let j = 0; j < 4; j = j + 1) { count = count + 1; } \
         } \
         for (let k = 0; k < 5; k = k + 1) { if (k % 2 === 1) { count = count + 10; } } \
         return count;",
    )
    .expect("program must run");
    // 3*4 = 12 plus two odd k values (1, 3) -> 12 + 20 = 32
    assert!(matches!(v, Value::Int(32)), "expected 32, got {v:?}");
}