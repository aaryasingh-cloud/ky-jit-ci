use jx_ir::backend::mssa::{MssaBuilder, MOp, MType, MValueId, PcssaOp};
use jx_ir::backend::mssa::continuation::{
    build_verified_exact_bytecode_exit_candidates, ExitKind, FrameLayout,
    PHASE_EXCEPTIONAL_COMPLETION,
};
use jx_ir::ir::pcssa::block::Terminator;
use jx_ir::lower::bytecode_to_pcssa::{build_all_views, LoweredBytecodeFunction};
use jx_ir::vm::bytecode::{Block, BytecodeFunction, BytecodeModule, Constant, Handler, Pc};
use jx_ir::vm::opcodes::Instr;

fn verified_source() -> (BytecodeModule, LoweredBytecodeFunction) {
    let f = BytecodeFunction {
        name: "throw_and_catch".into(), param_count: 0, register_count: 2,
        constants: vec![Constant::Int(42)],
        blocks: vec![
            Block { instrs: vec![Instr::Const { dst: 0, k: 0 }, Instr::Throw { val: 0 }] },
            Block { instrs: vec![Instr::Catch { dst: 1 }, Instr::Ret { val: 1 }] },
        ],
        handlers: vec![Handler {
            start: Pc::new(0, 1), end: Pc::new(1, 0),
            handler: Pc::new(1, 0), catch_reg: 1,
        }], markers: vec![], src_map: vec![],
    };
    let module = BytecodeModule::new(vec![f], 0);
    let lowered = build_all_views(&module).expect("verified bytecode-to-PCSSA");
    (module, lowered.into_iter().next().unwrap())
}

fn machine_throw(lowered: &LoweredBytecodeFunction) -> jx_ir::backend::mssa::MFunction {
    // This is exactly the verified bytecode branch realization performed by
    // the Metal admission stage: only the covered Throw becomes MOp::Throw.
    let (edge, inst, _) = lowered.exceptional_edges[0];
    let (block, _) = lowered.view.edges[&edge];
    let mut v = lowered.view.clone();
    let thrown = match &v.insts[&inst].op {
        PcssaOp::Other { operands, .. } => operands[0],
        other => panic!("unexpected throw opcode {other:?}"),
    };
    v.terminators.insert(block, Terminator::Throw { value: thrown });
    MssaBuilder::lower_function(&v)
}

#[test]
fn f39_exact_throw_pc_survives_synthetic_mssa_ids() {
    let (module, lowered) = verified_source();
    let machine = machine_throw(&lowered);
    let layout = FrameLayout::new(&machine);
    let maps = build_verified_exact_bytecode_exit_candidates(&machine, &layout, &module, &lowered)
        .expect("verified VM-source transfer state");
    let exits: Vec<_> = maps.vm_transfer_exits().collect();
    assert_eq!(exits.len(), 1, "only exact covered Throw is transferable");
    let (machine_id, exit) = exits[0];
    assert!(matches!(exit.kind, ExitKind::Exception));
    assert_eq!(exit.bytecode_pc, Pc::new(0, 1).to_u64());
    assert_ne!(exit.bytecode_pc, machine_id.0 as u64,
        "machine-generated terminator ID must not be misread as bytecode PC");
    assert_eq!(exit.transfer_phase, PHASE_EXCEPTIONAL_COMPLETION);
    assert!(!exit.is_complete(), "source PC alone cannot prove guest registers and GC receipts");
    assert!(exit.unresolved.contains(&jx_ir::ir::pcssa::ids::ValueId(u32::MAX)),
        "the missing guest-frame reconciliation proof must block wire emission");
    assert_eq!(maps, build_verified_exact_bytecode_exit_candidates(&machine, &layout, &module, &lowered).unwrap(),
        "verified exit metadata must be deterministic");
}

#[test]
fn f39_generated_guard_cannot_guess_pc_or_replay_effects() {
    let (module, lowered) = verified_source();
    let mut machine = machine_throw(&lowered);
    let guard = machine.add_inst(machine.entry,
        MOp::Guard { cond: MValueId(0), trap: 99 }, MType::Void);
    let layout = FrameLayout::new(&machine);
    let maps = build_verified_exact_bytecode_exit_candidates(&machine, &layout, &module, &lowered).unwrap();
    assert!(!maps.exits.contains_key(&guard),
        "a fabricated before-effects site must NOT get a continuation record");
    assert_eq!(maps.vm_transfers().count(), 1);
}

#[test]
fn f39_invalid_bytecode_source_mapping_fails_closed() {
    let (module, mut lowered) = verified_source();
    let machine = machine_throw(&lowered);
    let layout = FrameLayout::new(&machine);
    let source_id = lowered.exceptional_edges[0].1;
    lowered.bytecode_pc.insert(source_id, Pc::new(u32::MAX, 0));
    let err = build_verified_exact_bytecode_exit_candidates(&machine, &layout, &module, &lowered)
        .expect_err("incorrect bytecode provenance is a hard refusal");
    assert!(err.contains("source correspondence"), "{err}");
}

#[test]
fn f39_mismatched_machine_block_refuses_a_false_throw_origin() {
    let (module, lowered) = verified_source();
    let mut machine = machine_throw(&lowered);
    for inst in machine.insts.values_mut() {
        if matches!(inst.op, MOp::Throw { .. }) {
            inst.block.0 = u32::MAX;
        }
    }
    let layout = FrameLayout::new(&machine);
    let maps = build_verified_exact_bytecode_exit_candidates(&machine, &layout, &module, &lowered).unwrap();
    assert!(maps.vm_transfer_exits().next().is_none(),
        "foreign machine control-flow must not inherit a source exception PC");
}
