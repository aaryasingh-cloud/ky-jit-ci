//! Run in its own test executable. Tier-1 counters are process-wide.
#![cfg(all(target_arch = "x86_64", target_os = "linux"))]
use jx_ir::{
    backend::baseline::CompiledUnit,
    frontend::parse_script_only,
    lower::semantic_to_bytecode::BytecodeLowerer,
    runtime::value::Value,
    vm::{bytecode::BytecodeModule, interpreter::Interpreter, verify::verify_module},
};

fn lower(src: &str) -> BytecodeModule {
    let m = BytecodeLowerer::lower_program(&parse_script_only(src).unwrap())
        .unwrap()
        .module;
    verify_module(&m).unwrap();
    m
}

use jx_ir::{backend::baseline::direct_lexical_counts, vm::opcodes::Instr};

#[test]
fn emitted_reads_bypass_dispatch_on_both_opcodes() {
    let enabled = std::env::var("JX_BL_LEXICAL").as_deref() != Ok("0")
        && std::env::var("JX_VM_ENV_SLOT").as_deref() != Ok("0");
    for ordinary in [false, true] {
        let mut m = lower("var g=0; function read(){return g;} var out=0; for(var i=0;i<100;i++){g=i;out+=read();}");
        if ordinary {
            // The source lowerer uses strict reads for resolved identifiers.
            // Exercise the other verified opcode with the same bound names.
            for f in &mut m.functions {
                // Only strict reads carry a call marker. Rebuild that
                // metadata alongside the instruction, then verify again.
                let blocks = &f.blocks;
                f.markers.retain(|m| {
                    m.kind != jx_ir::vm::bytecode::MarkerKind::Call
                        || !matches!(
                            blocks[m.pc.block as usize].instrs[m.pc.offset as usize],
                            Instr::GetEnvStrict { .. }
                        )
                });
                for block in &mut f.blocks {
                    for op in &mut block.instrs {
                        if let Instr::GetEnvStrict { dst, name } = *op {
                            *op = Instr::GetEnv { dst, name };
                        }
                    }
                }
            }
            verify_module(&m).unwrap();
        }
        let mut vm = Interpreter::new();
        vm.run(&m).unwrap();
        assert_eq!(read_out(&vm), Value::Int(4950));
        let mut native = Interpreter::new();
        let mut unit = CompiledUnit::compile(&m).unwrap();
        let before = direct_lexical_counts();
        unit.run_program(&mut native).unwrap();
        let after = direct_lexical_counts();
        let reads = if ordinary {
            after.1 - before.1
        } else {
            after.0 - before.0
        };
        eprintln!(
            "ordinary={ordinary} emitted={reads} slow={}",
            after.2 - before.2
        );
        assert_eq!(read_out(&native), Value::Int(4950));
        if enabled {
            assert!(reads >= 99);
        } else {
            assert_eq!(reads, 0);
        }
    }
}
fn read_out(vm: &Interpreter) -> Value {
    let Value::Object(g) = vm.global_env.clone().unwrap() else {
        panic!()
    };
    let h = jx_ir::vm::helpers::heap_get(&vm.heap, g).unwrap();
    let slot = vm
        .heap
        .get_shape(h.shape_id)
        .unwrap()
        .field_names
        .iter()
        .position(|n| n == "out")
        .unwrap();
    h.fields[slot].clone()
}
