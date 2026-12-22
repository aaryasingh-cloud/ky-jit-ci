//! Throwaway diagnostic: dump the lowered bytecode of the Tier-1 test
//! programs so the emitter's label/block assumptions can be checked.

use jx_ir::frontend::lexer::tokenize;
use jx_ir::frontend::parser::Parser;
use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
use jx_ir::vm::bytecode::BytecodeModule;
use jx_ir::vm::opcodes::Instr;
use jx_ir::vm::opcodes::Opcode;

fn module_of(src: &str) -> BytecodeModule {
    let toks = tokenize(src).expect("tokenize");
    let prog = Parser::new(toks, true).parse_program().expect("parse");
    BytecodeLowerer::lower_program(&prog).expect("lower").module
}

fn dump(src: &str, label: &str) {
    let m = module_of(src);
    eprintln!("=== {label}: {} functions, entry={}", m.functions.len(), m.entry);
    for (i, f) in m.functions.iter().enumerate() {
        eprintln!(
            "  fn[{i}] {:?} params={} regs={} blocks={} handlers={} markers={} consts={:?}",
            f.name,
            f.param_count,
            f.register_count,
            f.blocks.len(),
            f.handlers.len(),
            f.markers.len(),
            f.constants.len()
        );
        for (bi, b) in f.blocks.iter().enumerate() {
            for (oi, ins) in b.instrs.iter().enumerate() {
                eprintln!("    b{bi}.{oi}: {:?} [{:?}]", ins, ins.opcode());
            }
        }
    }
}

#[test]
fn dump_programs() {
    dump(
        r#"
function fib(n) {
  if (n < 2) { return n; }
  return fib(n - 1) + fib(n - 2);
}
var out = 0;
for (var i = 0; i < 3; i++) { out = fib(18); }
"#,
        "fib",
    );
    dump(
        r#"
var out = 0;
var acc = 0;
for (var i = 0; i < 20000; i++) {
  acc = acc + i;
  if (acc > 1000000) { acc = acc - 1000000; }
}
out = acc;
"#,
        "loop",
    );
    dump(
        r#"
function makeCounter(start) {
  var count = start;
  return function bump() {
    count = count + 1;
    return count;
  };
}
var out = 0;
var c = makeCounter(10);
for (var i = 0; i < 50; i++) { out = c(); }
"#,
        "closure",
    );
    dump(
        r#"
function Packet(x, y, z) {
  this.x = x;
  this.y = y;
  this.z = z;
}
var out = 0;
for (var i = 0; i < 20000; i++) {
  var p = new Packet(i, i + 1, i + 2);
  out = out + p.x + p.y + p.z;
}
"#,
        "packet",
    );
    let _ = Opcode::Ret;
    let _: Option<Instr> = None;
}