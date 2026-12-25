//! Throwaway: run the smallest possible Tier-1 program under gdb so a crash
//! can be localised to one emitted instruction.

// The library already exposes this module as `jx_ir::backend::baseline`
// (`src/lib.rs`: `pub mod baseline;`). Use it directly instead of
// `#[path]`-including the source into this external crate: that trick
// re-compiles the module outside `jx_ir`, so every internal `pub(crate)`
// helper it calls becomes unreachable (E0624 × 61).
use jx_ir::backend::baseline::CompiledUnit;
use jx_ir::frontend::lexer::tokenize;
use jx_ir::frontend::parser::Parser;
use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
use jx_ir::runtime::value::Value;
use jx_ir::vm::bytecode::BytecodeModule;
use jx_ir::vm::interpreter::Interpreter;

fn module_of(src: &str) -> BytecodeModule {
    let toks = tokenize(src).expect("tokenize");
    let prog = Parser::new(toks, true).parse_program().expect("parse");
    BytecodeLowerer::lower_program(&prog).expect("lower").module
}

fn dump_code(unit: &CompiledUnit, m: &BytecodeModule) {
    for (i, f) in m.functions.iter().enumerate() {
        if let Some(entry) = unit.entry_of(i) {
            let len = unit.code_len(i);
            let bytes = unsafe { std::slice::from_raw_parts(entry as *const u8, len) };
            eprintln!("fn[{i}] {:?} entry={entry:#x} len={len}", f.name);
            for (c, b) in bytes.chunks(16).enumerate() {
                let hex: Vec<String> = b.iter().map(|x| format!("{x:02x}")).collect();
                eprintln!("  +{:04x}: {}", c * 16, hex.join(" "));
            }
            for (off, pc) in &unit.pc_map_of(i) {
                eprintln!("    pc {:?} at +{off}", pc);
            }
        } else {
            eprintln!("fn[{i}] {:?} NOT COMPILED", f.name);
        }
    }
}

#[test]
fn minimal() {
    // The simplest possible program: one constant add, stored in a global.
    let src = "var out = 0; out = 1 + 2;";
    let m = module_of(src);
    let mut unit = CompiledUnit::compile(&m).expect("compile");
    dump_code(&unit, &m);
    let mut vm = Interpreter::new();
    let v = unit.run_program(&mut vm);
    eprintln!("result: {v:?}");
    let g = read_global(&vm, "out");
    eprintln!("out = {g:?}");
    assert_eq!(g, Some(Value::Int(3)));
}

fn read_global(interp: &Interpreter, name: &str) -> Option<Value> {
    let genv = interp.global_env.clone()?;
    let Value::Object(o) = genv else {
        return None;
    };
    let h = jx_ir::vm::helpers::heap_get(&interp.heap, o).ok()?;
    let shape = interp.heap.get_shape(h.shape_id)?;
    let slot = shape.field_names.iter().position(|f| f == name)?;
    h.fields.get(slot).cloned()
}