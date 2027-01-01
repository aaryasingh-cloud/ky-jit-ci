#![cfg(test)]
//! Taxonomy repro tests for the JX-VM bytecode path (t2_taxonomy repros):
//!
//! - `ssa-try-throw/repro1.js` — `do { try { … break; } catch (e) { … } finally
//!   { … } } while (0)` — an abrupt `break` crossing a try must run the
//!   covering finally first, then transfer to the break target.
//! - `ssa-async-gen-fn/repro1.js` — `function* g() { yield; }` + `it.next()`
//!   twice → `{value: undefined, done: false}` then `{value: undefined, done:
//!   true}` (node prints `{"done":false} {"done":true}`).
//!
//! The frontend lowerer (`src/lower/semantic_to_bytecode.rs`, another agent's
//! file) does not emit `Break`/`Continue`/`Yield`/`Await`/`DoWhile` yet, so
//! these tests build the equivalent bytecode by hand (same layout the lowerer
//! documents in `lower_try`) and run it through the public pipeline:
//! build → `verify_module` → `Interpreter::run` → assert. Source-level
//! try/catch/finally cases go through `vm::run_source` (parse → lower →
//! verify → interpret) end to end. Expected values were cross-checked with
//! `node` on the original repro files.

use super::bytecode::*;
use super::interpreter::Interpreter;
use super::opcodes::*;
use super::verify::verify_module;
use crate::reference::interpreter::Value;
use crate::vm::helpers::heap_get;

// ---------------------------------------------------------------------------
// Tiny bytecode builder (test-only). `finish` auto-emits the Alloc/Call/
// Safepoint markers the structural verifier requires, so every module built
// here passes `verify_module` by construction.
// ---------------------------------------------------------------------------

struct FnB {
    name: String,
    param_count: u32,
    regs: u32,
    constants: Vec<Constant>,
    blocks: Vec<Vec<Instr>>,
    handlers: Vec<Handler>,
}

impl FnB {
    fn new(name: &str, param_count: u32, regs: u32) -> Self {
        FnB {
            name: name.into(),
            param_count,
            regs,
            constants: Vec::new(),
            blocks: vec![Vec::new()],
            handlers: Vec::new(),
        }
    }
    fn k(&mut self, c: Constant) -> ConstIdx {
        if let Some(i) = self.constants.iter().position(|x| *x == c) {
            return i as u32;
        }
        self.constants.push(c);
        (self.constants.len() - 1) as u32
    }
    fn ki(&mut self, i: i64) -> ConstIdx {
        self.k(Constant::Int(i))
    }
    fn ks(&mut self, s: &str) -> ConstIdx {
        self.k(Constant::Str(s.to_string()))
    }
    fn emit(&mut self, i: Instr) {
        self.blocks.last_mut().unwrap().push(i);
    }
    /// Emit a terminator and start a fresh block.
    fn seal(&mut self, i: Instr) {
        self.emit(i);
        self.blocks.push(Vec::new());
    }
    fn handler(&mut self, start: Pc, end: Pc, handler: Pc, catch_reg: Reg) {
        self.handlers.push(Handler { start, end, handler, catch_reg });
    }
    fn finish(mut self) -> BytecodeFunction {
        if self.blocks.last().map(|b| b.is_empty()).unwrap_or(false) {
            self.blocks.pop();
        }
        let mut markers = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            for (off, i) in blk.iter().enumerate() {
                let pc = Pc::new(b as u32, off as u32);
                let op = i.opcode();
                if op.may_allocate() {
                    markers.push(Marker { pc, kind: MarkerKind::Alloc });
                }
                if op.may_call() {
                    markers.push(Marker { pc, kind: MarkerKind::Call });
                }
                if op.is_safepoint() {
                    markers.push(Marker { pc, kind: MarkerKind::Safepoint });
                }
            }
        }
        BytecodeFunction {
            name: self.name,
            param_count: self.param_count,
            register_count: self.regs,
            constants: self.constants,
            blocks: self.blocks.into_iter().map(|instrs| Block { instrs }).collect(),
            handlers: self.handlers,
            markers,
            src_map: Vec::new(),
        }
    }
}

/// Build → verify → interpret. Returns the interpreter so tests can inspect
/// the heap after the run.
fn run_module(m: &BytecodeModule) -> (Result<Value, String>, Interpreter) {
    verify_module(m).expect("hand-built module must pass the structural verifier");
    let mut vm = Interpreter::new();
    let r = vm.run(m);
    (r, vm)
}

fn run(m: &BytecodeModule) -> Result<Value, String> {
    run_module(m).0
}

/// Read a heap object's fields (test inspection helper).
fn fields(vm: &Interpreter, v: &Value) -> Vec<Value> {
    match v {
        Value::Object(o) => heap_get(&vm.heap, *o).unwrap().fields.clone(),
        other => panic!("expected object, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// ssa-try-throw/repro1.js
//   var log = [];
//   do { try { log.push("try"); break; }
//        catch (e) { log.push("catch"); }
//        finally { log.push("finally"); } } while (0);
//   log.push("after");
//   → node: "try,finally,after"
// Encoded as digits (try=1, catch=2, finally=3, after=4): 134.
// Layout mirrors `lower_try`: [try body][catch C][finally-exc FE][finally-norm
// FN][after][exit]; handlers pushed finally-first, catch-last (the
// interpreter selects the LAST covering entry).
// ---------------------------------------------------------------------------

fn repro_try_module(try_tail: Instr) -> BytecodeModule {
    let mut b = FnB::new("<main>", 0, 5);
    let k0 = b.ki(0);
    let k10 = b.ki(10);
    let k1 = b.ki(1);
    let k2 = b.ki(2);
    let k3 = b.ki(3);
    let k4 = b.ki(4);
    // b0: setup + try body (try_start = (0,2))
    b.emit(Instr::Const { dst: 0, k: k0 }); // r0 = log = 0
    b.emit(Instr::Const { dst: 2, k: k10 }); // r2 = 10
    b.emit(Instr::Const { dst: 1, k: k1 }); // r1 = 1 ("try")
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(try_tail); // Break{5} / Jmp{3}
    // b1: catch C
    b.emit(Instr::Catch { dst: 3 });
    b.emit(Instr::Const { dst: 1, k: k2 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Jmp { target: 4 });
    // b2: finally-exceptional FE
    b.emit(Instr::Catch { dst: 4 });
    b.emit(Instr::Const { dst: 1, k: k3 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Throw { val: 4 });
    // b3: finally-normal FN
    b.emit(Instr::Const { dst: 1, k: k3 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Jmp { target: 5 });
    // b4: after the do-while (cond false)
    b.seal(Instr::Jmp { target: 5 });
    // b5: exit — log = log*10 + 4 ("after"), return
    b.emit(Instr::Const { dst: 1, k: k4 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Ret { val: 0 });
    // handlers: finally first, catch last (last covering wins)
    b.handler(Pc::new(0, 2), Pc::new(2, 0), Pc::new(2, 0), 4);
    b.handler(Pc::new(0, 2), Pc::new(1, 0), Pc::new(1, 0), 3);
    BytecodeModule::new(vec![b.finish()], 0)
}

#[test]
fn repro1_break_crossing_try_runs_finally_then_breaks() {
    // node repro1.js prints "try,finally,after" → digits 1,3,4 → 134
    let m = repro_try_module(Instr::Break { target: 5 });
    assert_eq!(run(&m), Ok(Value::Int(134)));
}

#[test]
fn try_normal_completion_runs_finally_normal_copy() {
    // Same shape but the try body falls through (no break): the finally's
    // normal copy runs → still 1,3,4 → 134 (without the finally it'd be 14).
    let m = repro_try_module(Instr::Jmp { target: 3 });
    assert_eq!(run(&m), Ok(Value::Int(134)));
}

#[test]
fn throw_in_try_caught_then_finally_on_normal_path() {
    // try { throw 9 } catch { log+=2 } finally { log+=3 } → after: 2,3,4 → 234
    // (node equivalent: "catch,finally,after")
    let mut b = FnB::new("<main>", 0, 5);
    let k0 = b.ki(0);
    let k10 = b.ki(10);
    let k9 = b.ki(9);
    let k2 = b.ki(2);
    let k3 = b.ki(3);
    let k4 = b.ki(4);
    b.emit(Instr::Const { dst: 0, k: k0 });
    b.emit(Instr::Const { dst: 2, k: k10 });
    b.emit(Instr::Const { dst: 4, k: k9 });
    b.seal(Instr::Throw { val: 4 });
    // b1: catch
    b.emit(Instr::Catch { dst: 3 });
    b.emit(Instr::Const { dst: 1, k: k2 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Jmp { target: 3 });
    // b2: FE
    b.emit(Instr::Catch { dst: 4 });
    b.emit(Instr::Const { dst: 1, k: k3 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Throw { val: 4 });
    // b3: FN
    b.emit(Instr::Const { dst: 1, k: k3 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Jmp { target: 4 });
    // b4: exit
    b.emit(Instr::Const { dst: 1, k: k4 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Ret { val: 0 });
    b.handler(Pc::new(0, 2), Pc::new(2, 0), Pc::new(2, 0), 4);
    b.handler(Pc::new(0, 2), Pc::new(1, 0), Pc::new(1, 0), 3);
    let m = BytecodeModule::new(vec![b.finish()], 0);
    assert_eq!(run(&m), Ok(Value::Int(234)));
}

// ---------------------------------------------------------------------------
// Nested try/finally with the SAME start pc (inner try is the first statement
// of the outer try body): an abrupt completion crossing both must run the
// inner finally, then the outer finally, then transfer.
//   try { try { log+=1; break OUT; } finally { log+=2; } } finally { log+=3; }
//   log+=4  → 1,2,3,4 → 1234
// Handlers are listed outer-first so "last covering wins" selects the
// innermost (the convention pinned by the vm::exceptions tests).
// ---------------------------------------------------------------------------

#[test]
fn break_crossing_nested_same_start_finallys_runs_inner_then_outer() {
    let mut b = FnB::new("<main>", 0, 5);
    let k0 = b.ki(0);
    let k10 = b.ki(10);
    let k1 = b.ki(1);
    let k2 = b.ki(2);
    let k3 = b.ki(3);
    let k4 = b.ki(4);
    // b0: setup + inner try body (outer try_start == inner try_start == (0,2))
    b.emit(Instr::Const { dst: 0, k: k0 });
    b.emit(Instr::Const { dst: 2, k: k10 });
    b.emit(Instr::Const { dst: 1, k: k1 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Break { target: 5 });
    // b1: inner FE
    b.emit(Instr::Catch { dst: 3 });
    b.emit(Instr::Const { dst: 1, k: k2 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Throw { val: 3 });
    // b2: inner FN
    b.emit(Instr::Const { dst: 1, k: k2 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Jmp { target: 4 });
    // b3: outer FE
    b.emit(Instr::Catch { dst: 4 });
    b.emit(Instr::Const { dst: 1, k: k3 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Throw { val: 4 });
    // b4: outer FN
    b.emit(Instr::Const { dst: 1, k: k3 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Jmp { target: 5 });
    // b5: exit
    b.emit(Instr::Const { dst: 1, k: k4 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Ret { val: 0 });
    // outer-first table order: last covering = innermost
    b.handler(Pc::new(0, 2), Pc::new(3, 0), Pc::new(3, 0), 4); // outer FE
    b.handler(Pc::new(0, 2), Pc::new(1, 0), Pc::new(1, 0), 3); // inner FE
    let m = BytecodeModule::new(vec![b.finish()], 0);
    assert_eq!(run(&m), Ok(Value::Int(1234)));
}

// ---------------------------------------------------------------------------
// Labeled continue crossing a try/finally (the parser desugars
// `outer: while … { continue outer; }` to `Continue { target: outer_head }`):
//   var i = 0, log = 0;
//   outer: while (i < 2) { i = i + 1; try { continue outer; } finally { log = log*10+3; } }
//   log = log*10+4;   → 3,3,4 → 334
// ---------------------------------------------------------------------------

#[test]
fn labeled_continue_crossing_finally_runs_finally_each_iteration() {
    let mut b = FnB::new("<main>", 0, 10);
    let k0 = b.ki(0);
    let k1 = b.ki(1);
    let k2 = b.ki(2);
    let k3 = b.ki(3);
    let k4 = b.ki(4);
    let k10 = b.ki(10);
    // b0: setup — log r0=0, ten r2=10, one r9=1, two r6=2, i r5=0
    b.emit(Instr::Const { dst: 0, k: k0 });
    b.emit(Instr::Const { dst: 2, k: k10 });
    b.emit(Instr::Const { dst: 9, k: k1 });
    b.emit(Instr::Const { dst: 6, k: k2 });
    b.emit(Instr::Const { dst: 5, k: k0 });
    b.seal(Instr::Jmp { target: 1 });
    // b1: outer cond — r7 = i < 2; if !r7 goto exit(6)
    b.emit(Instr::Lt { dst: 7, a: 5, b: 6 });
    b.emit(Instr::Not { dst: 8, a: 7 });
    b.seal(Instr::Jcc { cond: 8, target: 6 });
    // b2: loop body — i++; try { continue outer } (try_start = (2,1))
    b.emit(Instr::Add { dst: 5, a: 5, b: 9 });
    b.seal(Instr::Continue { target: 1 });
    // b3: FE — finally: log = log*10+3; rethrow
    b.emit(Instr::Catch { dst: 4 });
    b.emit(Instr::Const { dst: 1, k: k3 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Throw { val: 4 });
    // b4: FN — normal finally copy → loop end
    b.emit(Instr::Const { dst: 1, k: k3 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Jmp { target: 5 });
    // b5: loop end — back edge
    b.seal(Instr::LoopPoll { target: 1 });
    // b6: exit — log = log*10+4; return
    b.emit(Instr::Const { dst: 1, k: k4 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Ret { val: 0 });
    b.handler(Pc::new(2, 1), Pc::new(3, 0), Pc::new(3, 0), 4);
    let m = BytecodeModule::new(vec![b.finish()], 0);
    assert_eq!(run(&m), Ok(Value::Int(334)));
}

// ---------------------------------------------------------------------------
// Return crossing try/finally inside a callee: the finally runs (observable
// via a heap array passed as an argument) and the return value is delivered
// to the caller.
//   function f(log) { try { return 1; } finally { log.push("F"); } }
//   var log = []; var r = f(log); log.push(r); log.push("A"); return log;
//   → ["F", 1, "A"]
// ---------------------------------------------------------------------------

#[test]
fn return_crossing_finally_in_callee_runs_finally_and_delivers_value() {
    // f (fid 0): param r0 = log array
    let mut f = FnB::new("f", 1, 5);
    let k1 = f.ki(1);
    let kf = f.ks("F");
    // b0: try body — return 1 (try_start = (0,0))
    f.emit(Instr::Const { dst: 1, k: k1 });
    f.seal(Instr::Ret { val: 1 });
    // b1: FE — catch; log.push("F"); rethrow
    f.emit(Instr::Catch { dst: 3 });
    f.emit(Instr::Str { dst: 2, k: kf });
    f.emit(Instr::ArrayPush { dst: 4, arr: 0, val: 2 });
    f.seal(Instr::Throw { val: 3 });
    // b2: FN — normal finally copy → exit
    f.emit(Instr::Str { dst: 2, k: kf });
    f.emit(Instr::ArrayPush { dst: 4, arr: 0, val: 2 });
    f.seal(Instr::Jmp { target: 3 });
    // b3: exit — return undefined
    f.emit(Instr::Undef { dst: 1 });
    f.seal(Instr::Ret { val: 1 });
    f.handler(Pc::new(0, 0), Pc::new(1, 0), Pc::new(1, 0), 3);

    // <main> (fid 1)
    let mut m = FnB::new("<main>", 0, 6);
    let k0 = m.ki(0);
    let ka = m.ks("A");
    m.emit(Instr::Const { dst: 1, k: k0 });
    m.emit(Instr::NewArray { dst: 0, len: 1 }); // r0 = []
    m.emit(Instr::Closure { dst: 2, fid: 0 });
    m.emit(Instr::Call { dst: 3, callee: 2, args: vec![0] }); // r3 = f(log)
    m.emit(Instr::ArrayPush { dst: 4, arr: 0, val: 3 }); // log.push(r)
    m.emit(Instr::Str { dst: 5, k: ka });
    m.emit(Instr::ArrayPush { dst: 4, arr: 0, val: 5 }); // log.push("A")
    m.seal(Instr::Ret { val: 0 });

    let module = BytecodeModule::new(vec![f.finish(), m.finish()], 1);
    let (r, vm) = run_module(&module);
    let arr = r.expect("run must succeed");
    assert_eq!(
        fields(&vm, &arr),
        vec![Value::String("F".into()), Value::Int(1), Value::String("A".into())]
    );
}

// ---------------------------------------------------------------------------
// `return` inside the finally block overrides the suspended return:
//   function f() { try { return 1; } finally { return 2; } }  → f() == 2
// (node: 2)
// ---------------------------------------------------------------------------

#[test]
fn return_inside_finally_overrides_pending_return() {
    let mut f = FnB::new("f", 0, 4);
    let k1 = f.ki(1);
    let k2 = f.ki(2);
    // b0: try body — return 1
    f.emit(Instr::Const { dst: 1, k: k1 });
    f.seal(Instr::Ret { val: 1 });
    // b1: FE — catch; return 2 (the finally body ends abruptly, so the
    // lowerer's trailing rethrow lands in its own block b2)
    f.emit(Instr::Catch { dst: 3 });
    f.emit(Instr::Const { dst: 2, k: k2 });
    f.seal(Instr::Ret { val: 2 });
    // b2: FE's trailing rethrow (unreachable — the body returned)
    f.seal(Instr::Throw { val: 3 });
    // b3: FN — normal finally copy: return 2 as well
    f.emit(Instr::Const { dst: 2, k: k2 });
    f.seal(Instr::Ret { val: 2 });
    f.handler(Pc::new(0, 0), Pc::new(1, 0), Pc::new(1, 0), 3);

    let mut m = FnB::new("<main>", 0, 3);
    m.emit(Instr::Closure { dst: 0, fid: 0 });
    m.emit(Instr::Call { dst: 1, callee: 0, args: vec![] });
    m.seal(Instr::Ret { val: 1 });

    let module = BytecodeModule::new(vec![f.finish(), m.finish()], 1);
    assert_eq!(run(&module), Ok(Value::Int(2)));
}

// ---------------------------------------------------------------------------
// ssa-async-gen-fn/repro1.js
//   function* g() { yield; }
//   var it = g(); var a = it.next(); var b = it.next();
//   → node: {"done":false} {"done":true}  (value undefined → dropped by
//     JSON.stringify)
// The VM's eager model: calling g runs the body, collecting yields; the call
// returns a Generator object; next() pops the queue → {value, done}.
// The driver below returns the flat array [value1, done1, value2, done2, …].
// ---------------------------------------------------------------------------

/// <main> for generator repros: calls fid0 (a generator function) with no
/// args, calls `next` on the result `n_nexts` times, and returns the flat
/// array [value1, done1, value2, done2, ...].
/// Registers: r0=g, r1=it, r2="next", r3="value", r4="done", r5=slot idx,
/// r6=result array, r7=last iter result, r8=scratch.
fn gen_driver_module(g: BytecodeFunction, n_nexts: u32) -> BytecodeModule {
    let mut m = FnB::new("<main>", 0, 9);
    let k_next = m.ks("next");
    let k_value = m.ks("value");
    let k_done = m.ks("done");
    m.emit(Instr::Closure { dst: 0, fid: 0 }); // r0 = g
    m.emit(Instr::Call { dst: 1, callee: 0, args: vec![] }); // r1 = it = g()
    m.emit(Instr::Const { dst: 2, k: k_next });
    m.emit(Instr::Const { dst: 3, k: k_value });
    m.emit(Instr::Const { dst: 4, k: k_done });
    let k_len = m.ki(2 * n_nexts as i64);
    m.emit(Instr::Const { dst: 5, k: k_len });
    m.emit(Instr::NewArray { dst: 6, len: 5 }); // r6 = []
    for i in 0..n_nexts {
        m.emit(Instr::CallMethod { dst: 7, obj: 1, key: 2, args: vec![] }); // r7 = it.next()
        let k_slot = m.ki(2 * i as i64);
        m.emit(Instr::Const { dst: 5, k: k_slot });
        m.emit(Instr::GetProp { dst: 8, obj: 7, key: 3 }); // r8 = value
        m.emit(Instr::SetElem { arr: 6, idx: 5, val: 8 });
        let k_slot = m.ki(2 * i as i64 + 1);
        m.emit(Instr::Const { dst: 5, k: k_slot });
        m.emit(Instr::GetProp { dst: 8, obj: 7, key: 4 }); // r8 = done
        m.emit(Instr::SetElem { arr: 6, idx: 5, val: 8 });
    }
    m.seal(Instr::Ret { val: 6 });
    BytecodeModule::new(vec![g, m.finish()], 1)
}

#[test]
fn repro2_generator_bare_yield_next_twice() {
    // function* g() { yield; }  →  Yield r0, r1(undef); return undefined
    let mut g = FnB::new("«gen»g", 0, 3);
    g.emit(Instr::Undef { dst: 1 });
    g.emit(Instr::Yield { dst: 0, val: 1 });
    g.emit(Instr::Undef { dst: 2 });
    g.seal(Instr::Ret { val: 2 });
    let m = gen_driver_module(g.finish(), 2);
    let (r, vm) = run_module(&m);
    let arr = r.expect("generator repro must run");
    assert_eq!(
        fields(&vm, &arr),
        vec![Value::Undefined, Value::Bool(false), Value::Undefined, Value::Bool(true)],
        "node prints done:false then done:true"
    );
}

#[test]
fn generator_yield_values_yield_star_and_return_value() {
    // function* g() { yield 1; yield* [2, 3]; return 4; }
    // it.next() x4 → 1, 2, 3, then {value: 4, done: true}
    // Driven from source rather than hand-built bytecode: the lowerer
    // desugars a sync generator's `yield*` into the explicit iterator
    // protocol (spec §14.4.16), so this covers the real lowering plus the
    // real suspension path. node prints the same sequence.
    src_eq(
        "function* g() { yield 1; yield* [2, 3]; return 4; } \
         var it = g(); var s = ''; \
         for (var i = 0; i < 4; i++) { var r = it.next(); s += r.value + '/' + r.done + ';'; } \
         return s;",
        Value::String("1/false;2/false;3/false;4/true;".into()),
    );
    // `yield*` over a string delegates per code unit; the next() after the
    // delegated iterator is exhausted answers the generator's return value.
    src_eq(
        "function* h() { yield* 'ab'; } \
         var it2 = h(); var s2 = ''; \
         for (var i = 0; i < 3; i++) { var r2 = it2.next(); s2 += r2.value + '/' + r2.done + ';'; } \
         return s2;",
        Value::String("a/false;b/false;undefined/true;".into()),
    );
    // Delegating another generator: the inner body's yields surface on the
    // outer iterator, and the outer `yield 2` runs only after the inner one
    // is exhausted (node: 1, 7, 8, 2, then undefined/done).
    src_eq(
        "function* inner() { yield 7; yield 8; } \
         function* outer() { yield 1; yield* inner(); yield 2; } \
         var it3 = outer(); var s3 = ''; \
         for (var i = 0; i < 5; i++) { var r3 = it3.next(); s3 += r3.value + '/' + r3.done + ';'; } \
         return s3;",
        Value::String("1/false;7/false;8/false;2/false;undefined/true;".into()),
    );
}

#[test]
fn generator_return_method_yields_done_result() {
    // function* g() { yield 1; }  it.return(9) → {value: 9, done: true}
    let mut g = FnB::new("«gen»g", 0, 3);
    let k1 = g.ki(1);
    g.emit(Instr::Const { dst: 1, k: k1 });
    g.emit(Instr::Yield { dst: 0, val: 1 });
    g.emit(Instr::Undef { dst: 2 });
    g.seal(Instr::Ret { val: 2 });

    let mut m = FnB::new("<main>", 0, 10);
    let k_ret = m.ks("return");
    let k_value = m.ks("value");
    let k_done = m.ks("done");
    let k9 = m.ki(9);
    m.emit(Instr::Closure { dst: 0, fid: 0 });
    m.emit(Instr::Call { dst: 1, callee: 0, args: vec![] }); // r1 = it
    m.emit(Instr::Const { dst: 2, k: k_ret });
    m.emit(Instr::Const { dst: 3, k: k9 });
    m.emit(Instr::CallMethod { dst: 4, obj: 1, key: 2, args: vec![3] }); // r4 = it.return(9)
    m.emit(Instr::Const { dst: 5, k: k_value });
    m.emit(Instr::GetProp { dst: 6, obj: 4, key: 5 }); // r6 = value
    m.emit(Instr::Const { dst: 5, k: k_done });
    m.emit(Instr::GetProp { dst: 7, obj: 4, key: 5 }); // r7 = done
    let k2 = m.ki(2);
    m.emit(Instr::Const { dst: 8, k: k2 });
    m.emit(Instr::NewArray { dst: 9, len: 8 }); // r9 = [_, _]
    let k0 = m.ki(0);
    m.emit(Instr::Const { dst: 8, k: k0 });
    m.emit(Instr::SetElem { arr: 9, idx: 8, val: 6 });
    let k1 = m.ki(1);
    m.emit(Instr::Const { dst: 8, k: k1 });
    m.emit(Instr::SetElem { arr: 9, idx: 8, val: 7 });
    m.seal(Instr::Ret { val: 9 });

    let module = BytecodeModule::new(vec![g.finish(), m.finish()], 1);
    let (r, vm) = run_module(&module);
    let arr = r.expect("Generator.return must run");
    assert_eq!(fields(&vm, &arr), vec![Value::Int(9), Value::Bool(true)]);
}

#[test]
fn generator_throw_method_is_abrupt_uncaught() {
    // Eager model (matches the reference interpreter): it.throw(e) has no
    // suspended frame to resume into, so it is an abrupt uncaught completion.
    let mut g = FnB::new("«gen»g", 0, 3);
    let k1 = g.ki(1);
    g.emit(Instr::Const { dst: 1, k: k1 });
    g.emit(Instr::Yield { dst: 0, val: 1 });
    g.emit(Instr::Undef { dst: 2 });
    g.seal(Instr::Ret { val: 2 });

    let mut m = FnB::new("<main>", 0, 5);
    let k_throw = m.ks("throw");
    let k5 = m.ki(5);
    m.emit(Instr::Closure { dst: 0, fid: 0 });
    m.emit(Instr::Call { dst: 1, callee: 0, args: vec![] }); // r1 = it
    m.emit(Instr::Const { dst: 2, k: k_throw });
    m.emit(Instr::Const { dst: 3, k: k5 });
    m.emit(Instr::CallMethod { dst: 4, obj: 1, key: 2, args: vec![3] }); // it.throw(5)
    m.seal(Instr::Ret { val: 4 });

    let module = BytecodeModule::new(vec![g.finish(), m.finish()], 1);
    let err = run(&module).expect_err("Generator.throw must be an abrupt completion");
    // The thrown primitive renders like the reference `uncaught_err`.
    assert_eq!(err, "Error: Uncaught Int(5)");
}

// --- IteratorClose / IteratorStep accessor dispatch (source level) ------------
//
// node v22.23.5 verified for every expected string below.

#[test]
fn source_iterator_close_dispatches_a_return_getter() {
    // GetMethod(iterator, "return") on an accessor must CALL the getter and
    // then call its result — the raw-slot read would have returned the
    // getter function itself and called it with the wrong `this`.
    src_eq(
        "var log = [];\
         var it = { [Symbol.iterator]() { return this; },\
         next() { return { value: 1, done: false }; },\
         get return() { log.push('g'); return function() { log.push('c'); return {}; }; } };\
         function run() { for (var v of it) { break; } }\
         run(); log.join(',');",
        Value::String("g,c".into()),
    );
    // A getter that throws propagates (the original completion is normal).
    src_eq(
        "var log = [];\
         var it = { [Symbol.iterator]() { return this; },\
         next() { return { value: 1, done: false }; },\
         get return() { return function() { throw new Error('g-err'); }; } };\
         function run() { try { for (var v of it) { break; } } catch (e) { log.push(e.message); } }\
         run(); log.join(',');",
        Value::String("g-err".into()),
    );
    // A close error is DISCARDED when the loop body threw: the original
    // completion wins (spec IteratorClose, step 7).
    src_eq(
        "var log = [];\
         var it = { [Symbol.iterator]() { return this; },\
         next() { return { value: 1, done: false }; },\
         get return() { log.push('g'); return function() { log.push('c'); throw new Error('close-err'); }; } };\
         function run() { try { for (var v of it) { throw new Error('body-err'); } } catch (e) { log.push('caught:' + e.message); } }\
         run(); log.join(',');",
        Value::String("g,c,caught:body-err".into()),
    );
    // A non-object close result is a TypeError.
    src_eq(
        "var log = [];\
         var it = { [Symbol.iterator]() { return this; },\
         next() { return { value: 1, done: false }; },\
         return() { log.push('c'); return 5; } };\
         function run() { try { for (var v of it) { break; } } catch (e) { log.push('caught:' + e.name); } }\
         run(); log.join(',');",
        Value::String("c,caught:TypeError".into()),
    );
    // `return: null` (and undefined) means "no close".
    src_eq(
        "var log = [];\
         var it = { [Symbol.iterator]() { return this; },\
         next() { return { value: 1, done: false }; }, return: null };\
         function run() { for (var v of it) { break; } log.push('done'); }\
         run(); log.join(',');",
        Value::String("done".into()),
    );
}

#[test]
fn source_iterator_done_getter_is_to_boolean_coerced() {
    // `done` is read through IteratorComplete → ToBoolean, so a getter
    // returning a truthy OBJECT stops the loop and a getter returning 0
    // keeps it going.
    src_eq(
        "var log = []; var n = 0;\
         var it = { [Symbol.iterator]() { return this; },\
         next() { return { get done() { log.push('d'); return n++ > 0; }, value: 42 }; } };\
         function run() { for (var v of it) { log.push('v' + v); break; } }\
         run(); log.join(',');",
        Value::String("d,v42".into()),
    );
    src_eq(
        "var log = [];\
         var it = { [Symbol.iterator]() { return this; },\
         next() { return { get done() { log.push('d'); return {}; }, value: 1 }; } };\
         function run() { for (var v of it) { log.push('v'); } }\
         run(); log.join(',');",
        Value::String("d".into()),
    );
    src_eq(
        "var log = []; var m = 0;\
         var it = { [Symbol.iterator]() { return this; },\
         next() { return { get done() { log.push('d'); return m++; }, value: 7 }; } };\
         function run() { for (var v of it) { log.push('v' + v); } }\
         run(); log.join(',');",
        Value::String("d,v7,d".into()),
    );
    // `done: true` on the FIRST next() returns without calling `return`
    // (spec ForIn/OfBodyEvaluation step: "If done is true, return V").
    src_eq(
        "var log = [];\
         var it = { [Symbol.iterator]() { return this; },\
         next() { return { done: true, value: undefined }; },\
         return() { log.push('closed'); return {}; } };\
         function run() { for (var v of it) { log.push('body'); } }\
         run(); log.join(',');",
        Value::String("".into()),
    );
}

#[test]
fn source_for_of_fetches_next_once_before_the_first_iteration() {
    // The `next` method is hoisted out of the loop (CallThis), so replacing
    // `it.next` inside the body cannot change which method is called.
    src_eq(
        "var log = [];\
         var it = { [Symbol.iterator]() { return this; },\
         next() { log.push('call'); return { value: 1, done: false }; } };\
         function run() { for (var v of it) { log.push('body');\
         it.next = function() { log.push('replaced'); return { done: true }; }; break; } }\
         run(); log.join(',');",
        Value::String("call,body".into()),
    );
    // One call per iteration (IteratorRecord), not one per loop test.
    src_eq(
        "var log = []; var n = 0;\
         var it = { [Symbol.iterator]() { return this; },\
         next() { log.push('call'); n++; return { value: n, done: n >= 2 }; } };\
         function run() { for (var v of it) { log.push('b' + v); } }\
         run(); log.join(',');",
        Value::String("call,b1,call".into()),
    );
    // A replacement installed BEFORE the loop is what the loop uses.
    src_eq(
        "var log = [];\
         var it = { [Symbol.iterator]() { return this; },\
         next() { log.push('orig'); return { value: 1, done: false }; } };\
         it.next = function() { log.push('new'); return { value: 9, done: true }; };\
         function run() { for (var v of it) { log.push('b' + v); } }\
         run(); log.join(',');",
        Value::String("new".into()),
    );
}

#[test]
fn source_undefined_is_a_readable_binding() {
    // `undefined` is a real global binding (seeded by
    // init_standard_builtins), not a closed-world unknown name: the env
    // walk must treat an existing slot holding `undefined` as a hit, and
    // `<main>` must lower it to the literal.
    src_eq("var a = undefined; a === undefined;", Value::Bool(true));
    src_eq("function f() { return undefined; } f();", Value::Undefined);
    src_eq("typeof undefined;", Value::String("undefined".into()));
    // A captured `var x;` (value undefined) must read as undefined too.
    src_eq(
        "function g() { var x; return function() { return x; }; } g()();",
        Value::Undefined,
    );
    // A shadowing local binding still wins over the global.
    src_eq(
        "function h() { var undefined = 5; return undefined; } h();",
        Value::Int(5),
    );
}

#[test]
fn yield_outside_generator_body_is_clean_err() {
    // The interpreter double-checks the «gen» marker: a Yield in an ordinary
    // function is a clean Err, never a panic or a wrong value.
    let mut f = FnB::new("f", 0, 3);
    f.emit(Instr::Undef { dst: 1 });
    f.emit(Instr::Yield { dst: 0, val: 1 });
    f.seal(Instr::Ret { val: 0 });
    let m = BytecodeModule::new(vec![f.finish()], 0);
    let err = run(&m).expect_err("yield outside a generator body must fail");
    assert!(err.contains("yield outside a generator body"), "got: {err}");
}

// ---------------------------------------------------------------------------
// Async: calling an «async» function runs until its first Await; the
// verified frame then resumes through the Promise job checkpoint.
//   async function f() { return 42; }  var p = f(); await p;  → 42
// ---------------------------------------------------------------------------

#[test]
fn async_call_returns_fulfilled_promise_and_await_unwraps_it() {
    // f (fid 0, «async»f): return 42
    let mut f = FnB::new("«async»f", 0, 2);
    let k42 = f.ki(42);
    f.emit(Instr::Const { dst: 0, k: k42 });
    f.seal(Instr::Ret { val: 0 });

    // <main> (fid 1): r1 = f(); r2 = await r1; return r2
    let mut m = FnB::new("<main>", 0, 3);
    m.emit(Instr::Closure { dst: 0, fid: 0 });
    m.emit(Instr::Call { dst: 1, callee: 0, args: vec![] }); // r1 = promise
    m.emit(Instr::Await { dst: 2, val: 1 }); // r2 = await promise → 42
    m.seal(Instr::Ret { val: 2 });

    let module = BytecodeModule::new(vec![f.finish(), m.finish()], 1);
    assert_eq!(run(&module), Ok(Value::Int(42)));
}

#[test]
fn await_of_non_promise_passes_value_through() {
    // await 5 → 5 (never throws, no allocation)
    let mut m = FnB::new("<main>", 0, 2);
    let k5 = m.ki(5);
    m.emit(Instr::Const { dst: 0, k: k5 });
    m.emit(Instr::Await { dst: 1, val: 0 });
    m.seal(Instr::Ret { val: 1 });
    let module = BytecodeModule::new(vec![m.finish()], 0);
    assert_eq!(run(&module), Ok(Value::Int(5)));
}

#[test]
fn async_function_awaiting_a_promise_param() {
    // async function f() { return 42; }
    // async function h(p) { return await p; }
    // await h(f()) → 42
    let mut f = FnB::new("«async»f", 0, 2);
    let k42 = f.ki(42);
    f.emit(Instr::Const { dst: 0, k: k42 });
    f.seal(Instr::Ret { val: 0 });

    let mut h = FnB::new("«async»h", 1, 2);
    h.emit(Instr::Await { dst: 1, val: 0 }); // r1 = await p (param r0)
    h.seal(Instr::Ret { val: 1 });

    let mut m = FnB::new("<main>", 0, 5);
    m.emit(Instr::Closure { dst: 0, fid: 0 });
    m.emit(Instr::Call { dst: 1, callee: 0, args: vec![] }); // r1 = promise(42)
    m.emit(Instr::Closure { dst: 2, fid: 1 });
    m.emit(Instr::Call { dst: 3, callee: 2, args: vec![1] }); // r3 = h(p) → promise(42)
    m.emit(Instr::Await { dst: 4, val: 3 }); // r4 = await r3 → 42
    m.seal(Instr::Ret { val: 4 });

    let module = BytecodeModule::new(vec![f.finish(), h.finish(), m.finish()], 2);
    assert_eq!(run(&module), Ok(Value::Int(42)));
}

// ---------------------------------------------------------------------------
// Source-level end-to-end through the public `vm::run_source` entry point
// (parse → lower → verify → interpret). These exercise the real lowerer's
// try/catch/finally/throw output; the hand-built modules above cover the
// opcodes the lowerer does not emit yet (Break/Continue/Yield/Await).
// ---------------------------------------------------------------------------

#[test]
fn source_try_catch_returns_caught_value() {
    assert_eq!(
        super::run_source("try { throw 7; } catch (e) { return e; }"),
        Ok(Value::Int(7))
    );
}

#[test]
fn source_throw_through_inner_finally_reaches_outer_catch() {
    assert_eq!(
        super::run_source("try { try { throw 1; } finally { } } catch (e) { return 5; }"),
        Ok(Value::Int(5))
    );
}

#[test]
fn source_return_crossing_finally_in_function() {
    assert_eq!(
        super::run_source("function f() { try { return 1; } finally { } } return f();"),
        Ok(Value::Int(1))
    );
}

#[test]
fn source_return_inside_finally_overrides() {
    assert_eq!(
        super::run_source("function f() { try { return 1; } finally { return 2; } } return f();"),
        Ok(Value::Int(2))
    );
}

#[test]
fn source_rethrow_from_catch_through_finally_to_outer_catch() {
    assert_eq!(
        super::run_source(
            "try { try { throw 1; } catch (e) { throw 2; } finally { } } catch (e2) { return e2; }"
        ),
        Ok(Value::Int(2))
    );
}

#[test]
fn source_uncaught_throw_is_err_not_panic() {
    let err = super::run_source("try { throw 1; } finally { }").expect_err("must be uncaught");
    // A thrown primitive renders like the reference `uncaught_err`.
    assert_eq!(err, "Error: Uncaught Int(1)");
}

#[test]
fn source_while_loop_runs() {
    assert_eq!(
        crate::vm::run_source("var i = 0; while (i < 3) { i = i + 1; } return i;"),
        Ok(Value::Int(3))
    );
}

#[test]
fn source_lowerer_unsupported_constructs_are_clean_err() {
    // Constructs the lowerer still does not emit must surface as a clean
    // Err from run_source, never a panic. (for-of / for-in / switch, update
    // exprs, compound assignment, ternary and destructuring declarations
    // ARE lowered now — see the source_update_*/source_compound_*/
    // source_ternary_*/source_dstr_* tests below. Classes ARE lowered now —
    // see the source_class_* tests below.)
    // `with` and array-literal holes ARE lowered now (dynamic scope /
    // hole slots) — see source_with_* and array_literal_holes_lower.
    // `break` with no enclosing loop/switch is a clean Err.
    let e4 = super::run_source("break;").expect_err("break outside loop");
    assert!(e4.contains("break outside of a loop or switch"), "got: {e4}");
    // `continue` outside a loop (a switch is not a continue target).
    let e5 = super::run_source("switch (1) { case 1: continue; }").expect_err("continue in switch");
    assert!(e5.contains("continue outside of a loop"), "got: {e5}");
}

// ---------------------------------------------------------------------------
// Source-level end-to-end for the lowerer's control-flow / suspension wave:
// do-while, break/continue (labeled ones arrive via the parser's flag
// desugar), generators (yield / yield*), async (await). Every expected
// value below was cross-checked with node v22.23.5 on the equivalent
// program (console.log replaced by `return` — the VM has no host console).
// ---------------------------------------------------------------------------

#[test]
fn source_do_while_runs_body_then_loops() {
    // node: var s=0,i=0; do { s=s*10+1; i=i+1; } while (i<3); s*10+2 → 1112
    assert_eq!(
        super::run_source(
            "var s = 0; var i = 0; do { s = s * 10 + 1; i = i + 1; } while (i < 3); return s * 10 + 2;"
        ),
        Ok(Value::Int(1112))
    );
}

#[test]
fn source_do_while_continue_rechecks_condition() {
    // node: i=1,2 continue; i=3,4,5 accumulate → 345
    assert_eq!(
        super::run_source(
            "var i = 0; var s = 0; do { i = i + 1; if (i < 3) { continue; } s = s * 10 + i; } while (i < 5); return s;"
        ),
        Ok(Value::Int(345))
    );
}

#[test]
fn source_labeled_continue_and_break_in_while() {
    // node: outer: while (i<10) { i++; if (i==2) continue outer; if (i==4) break outer; log… } → 137
    assert_eq!(
        super::run_source(
            "var log = 0; var i = 0; outer: while (i < 10) { i = i + 1; if (i == 2) { continue outer; } if (i == 4) { break outer; } log = log * 10 + i; } return log * 10 + 7;"
        ),
        Ok(Value::Int(137))
    );
}

#[test]
fn source_labeled_break_out_of_nested_while() {
    // node: outer: while(true) { inner while… break outer at j==3 } → 129
    assert_eq!(
        super::run_source(
            "var log = 0; outer: while (true) { var j = 0; while (j < 5) { j = j + 1; if (j == 3) { break outer; } log = log * 10 + j; } log = log * 10 + 8; } return log * 10 + 9;"
        ),
        Ok(Value::Int(129))
    );
}

#[test]
fn source_do_while_break_crossing_try_finally() {
    // node (t3_taxonomy/try-throw-ssa-fallback repro shape): "try,finally,after" → 134
    assert_eq!(
        super::run_source(
            "var log = 0; do { try { log = log * 10 + 1; break; } catch (e) { log = log * 10 + 2; } finally { log = log * 10 + 3; } } while (0); return log * 10 + 4;"
        ),
        Ok(Value::Int(134))
    );
}

#[test]
fn source_labeled_break_crossing_nested_try_catch_finally() {
    // node: 1,2,3,4 → 1234 (break skips both catches, runs both finallys)
    assert_eq!(
        super::run_source(
            "var log = 0; outer: do { try { try { log = log * 10 + 1; break outer; } catch (e) { log = log * 10 + 9; } finally { log = log * 10 + 2; } } catch (e2) { log = log * 10 + 8; } finally { log = log * 10 + 3; } } while (0); return log * 10 + 4;"
        ),
        Ok(Value::Int(1234))
    );
}

#[test]
fn source_labeled_continue_crossing_finally_each_iteration() {
    // node: 3,3,4 → 334
    assert_eq!(
        super::run_source(
            "var i = 0; var log = 0; outer: while (i < 2) { i = i + 1; try { continue outer; } finally { log = log * 10 + 3; } } return log * 10 + 4;"
        ),
        Ok(Value::Int(334))
    );
}

#[test]
fn source_non_loop_label_break() {
    // node: lbl: { 1; break lbl; 2 } 3 → 13 (parser wraps the body in
    // do…while(false), so the lowerer only sees a plain break in a do-while)
    assert_eq!(
        super::run_source(
            "var log = 0; lbl: { log = log * 10 + 1; if (true) { break lbl; } log = log * 10 + 2; } return log * 10 + 3;"
        ),
        Ok(Value::Int(13))
    );
}

#[test]
fn source_for_loop_with_continue() {
    // node: for (i=0..3) { if (i==2) continue; s=s*10+i } → 13
    assert_eq!(
        super::run_source(
            "var s = 0; for (var i = 0; i < 4; i = i + 1) { if (i == 2) { continue; } s = s * 10 + i; } return s;"
        ),
        Ok(Value::Int(13))
    );
}

#[test]
fn source_labeled_for_with_break() {
    // node: outer: for (i<5) { if (i==3) break outer; s=s*10+i } s*10+9 → 129
    assert_eq!(
        super::run_source(
            "var s = 0; outer: for (var i = 0; i < 5; i = i + 1) { if (i == 3) { break outer; } s = s * 10 + i; } return s * 10 + 9;"
        ),
        Ok(Value::Int(129))
    );
}

#[test]
fn source_for_without_condition_breaks() {
    // node: for (;;) { i++; if (i==3) break; } → 3
    assert_eq!(
        super::run_source("var i = 0; for (;;) { i = i + 1; if (i == 3) { break; } } return i;"),
        Ok(Value::Int(3))
    );
}

#[test]
fn source_generator_yield_yield_star_and_return_value() {
    // node (t2_taxonomy/ssa-async-gen-fn shape, extended):
    // function* g() { yield 1; yield* [2,3]; return 4; } — 4× next() →
    // values 1,2,3,4 with the last done → 12341
    assert_eq!(
        super::run_source(
            "function* g() { yield 1; yield* [2, 3]; return 4; } var it = g(); var s = 0; var r = it.next(); s = s * 10 + r.value; r = it.next(); s = s * 10 + r.value; r = it.next(); s = s * 10 + r.value; r = it.next(); s = s * 10 + r.value; if (r.done) { s = s * 10 + 1; } else { s = s * 10 + 0; } return s;"
        ),
        Ok(Value::Int(12341))
    );
}

#[test]
fn source_generator_bare_yield_next_twice_done_flags() {
    // node repro1.js prints {"done":false} {"done":true} → flags 1,2 → 12
    assert_eq!(
        super::run_source(
            "function* g() { yield; } var it = g(); var a = it.next(); var b = it.next(); var s = 0; if (!a.done) { s = s * 10 + 1; } if (b.done) { s = s * 10 + 2; } return s;"
        ),
        Ok(Value::Int(12))
    );
}

#[test]
fn source_async_function_await_and_then() {
    // Eager model: an async call answers a fulfilled promise; `await`
    // inside an async body unwraps it. (Top-level `await` is an identifier
    // in a classic script — the parser matches node there — so the await
    // lives inside the async body.)
    let src = "async function f() { return 42; } async function g() { var p = f(); return await p; } return g();";
    // `run_source_vm` keeps the interpreter so the promise's state fields can
    // be read off the heap (the completion value is the promise object).
    let (v, vm) = crate::vm::source::run_source_vm(src).expect("must run");
    // g() is a fulfilled promise wrapping 42 (the await unwrapped f()'s).
    match v {
        Value::Object(o) => {
            let h = heap_get(&vm.heap, o).expect("promise in range");
            assert_eq!(h.fields[0], Value::String("fulfilled".into()));
            assert_eq!(h.fields[1], Value::Int(42));
        }
        other => panic!("expected a promise object, got {other:?}"),
    }
}

#[test]
fn source_try_throw_repro_is_clean_err_not_panic() {
    // t3_taxonomy/try-throw-ssa-fallback/repro.js:
    //   try { throw 1; } catch (e) { undefined_var_xyz; }
    // node: ReferenceError at runtime (the catch body runs and reads an
    // unresolvable name). The VM lowers the read to a runtime `RefError`, so
    // the throw is catchable by an outer handler — either way a clean Err,
    // never a panic.
    let err = super::run_source("try { throw 1; } catch (e) { undefined_var_xyz; }")
        .expect_err("unknown variable must be an Err");
    assert!(
        err.contains("ReferenceError: undefined_var_xyz is not defined"),
        "got: {err}"
    );
    // …and it really is catchable at runtime, like node.
    let r = super::run_source(
        "try { try { throw 1; } catch (e) { undefined_var_xyz; } } \
         catch (e2) { return 'caught'; } return 'not caught';",
    );
    assert_eq!(r, Ok(Value::String("caught".into())), "must be catchable");
}


// ---------------------------------------------------------------------------
// Nested try/catch/finally, throw path: inner finally runs, then the OUTER
// CATCH takes the throw (catch has priority over the outer finally on the
// throw path), then the outer finally's normal copy runs on the way out.
//   try { try { log+=1; throw 9; } finally { log+=2; } }
//   catch (e) { log+=5; } finally { log+=3; }  log+=4;
//   → node: 1,2,5,3,4 → 12534
// ---------------------------------------------------------------------------

#[test]
fn throw_through_nested_finally_lands_in_outer_catch_then_outer_finally() {
    let mut b = FnB::new("<main>", 0, 7);
    let k0 = b.ki(0);
    let k10 = b.ki(10);
    let k1 = b.ki(1);
    let k2 = b.ki(2);
    let k3 = b.ki(3);
    let k4 = b.ki(4);
    let k5 = b.ki(5);
    let k9 = b.ki(9);
    // b0: setup + inner try body (all handlers share start (0,2))
    b.emit(Instr::Const { dst: 0, k: k0 });
    b.emit(Instr::Const { dst: 2, k: k10 });
    b.emit(Instr::Const { dst: 1, k: k1 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.emit(Instr::Const { dst: 4, k: k9 });
    b.seal(Instr::Throw { val: 4 });
    // b1: inner FE
    b.emit(Instr::Catch { dst: 3 });
    b.emit(Instr::Const { dst: 1, k: k2 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Throw { val: 3 });
    // b2: inner FN
    b.emit(Instr::Const { dst: 1, k: k2 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Jmp { target: 4 });
    // b3: outer C
    b.emit(Instr::Catch { dst: 5 });
    b.emit(Instr::Const { dst: 1, k: k5 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Jmp { target: 5 });
    // b4: outer FE
    b.emit(Instr::Catch { dst: 6 });
    b.emit(Instr::Const { dst: 1, k: k3 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Throw { val: 6 });
    // b5: outer FN
    b.emit(Instr::Const { dst: 1, k: k3 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Jmp { target: 6 });
    // b6: exit
    b.emit(Instr::Const { dst: 1, k: k4 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Ret { val: 0 });
    // table: outer first (FE before C), inner last — last covering wins
    b.handler(Pc::new(0, 2), Pc::new(4, 0), Pc::new(4, 0), 6); // outer FE
    b.handler(Pc::new(0, 2), Pc::new(3, 0), Pc::new(3, 0), 5); // outer C
    b.handler(Pc::new(0, 2), Pc::new(1, 0), Pc::new(1, 0), 3); // inner FE
    let m = BytecodeModule::new(vec![b.finish()], 0);
    assert_eq!(run(&m), Ok(Value::Int(12534)));
}

// ---------------------------------------------------------------------------
// Nested try/catch/finally, break path: break skips BOTH catches but runs
// BOTH finallys (inner first), then transfers out.
//   outer: do { try { try { log+=1; break outer; } catch(e){ log+=9; }
//                     finally { log+=2; } }
//               catch(e2){ log+=8; } finally { log+=3; } } while(0);
//   log+=4;   → node: 1,2,3,4 → 1234
// ---------------------------------------------------------------------------

#[test]
fn break_crossing_nested_try_catch_finally_skips_catches_runs_finallys() {
    let mut b = FnB::new("<main>", 0, 7);
    let k0 = b.ki(0);
    let k10 = b.ki(10);
    let k1 = b.ki(1);
    let k2 = b.ki(2);
    let k3 = b.ki(3);
    let k4 = b.ki(4);
    let k8 = b.ki(8);
    let k9 = b.ki(9);
    // b0: setup + inner try body
    b.emit(Instr::Const { dst: 0, k: k0 });
    b.emit(Instr::Const { dst: 2, k: k10 });
    b.emit(Instr::Const { dst: 1, k: k1 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Break { target: 7 });
    // b1: inner C
    b.emit(Instr::Catch { dst: 3 });
    b.emit(Instr::Const { dst: 1, k: k9 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Jmp { target: 3 });
    // b2: inner FE
    b.emit(Instr::Catch { dst: 4 });
    b.emit(Instr::Const { dst: 1, k: k2 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Throw { val: 4 });
    // b3: inner FN
    b.emit(Instr::Const { dst: 1, k: k2 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Jmp { target: 6 });
    // b4: outer C
    b.emit(Instr::Catch { dst: 5 });
    b.emit(Instr::Const { dst: 1, k: k8 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Jmp { target: 6 });
    // b5: outer FE
    b.emit(Instr::Catch { dst: 6 });
    b.emit(Instr::Const { dst: 1, k: k3 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Throw { val: 6 });
    // b6: outer FN
    b.emit(Instr::Const { dst: 1, k: k3 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Jmp { target: 7 });
    // b7: exit
    b.emit(Instr::Const { dst: 1, k: k4 });
    b.emit(Instr::Mul { dst: 0, a: 0, b: 2 });
    b.emit(Instr::Add { dst: 0, a: 0, b: 1 });
    b.seal(Instr::Ret { val: 0 });
    // table: outer first (FE before C), inner last
    b.handler(Pc::new(0, 2), Pc::new(5, 0), Pc::new(5, 0), 6); // outer FE
    b.handler(Pc::new(0, 2), Pc::new(4, 0), Pc::new(4, 0), 5); // outer C
    b.handler(Pc::new(0, 2), Pc::new(2, 0), Pc::new(2, 0), 4); // inner FE
    b.handler(Pc::new(0, 2), Pc::new(1, 0), Pc::new(1, 0), 3); // inner C
    let m = BytecodeModule::new(vec![b.finish()], 0);
    assert_eq!(run(&m), Ok(Value::Int(1234)));
}

// ---------------------------------------------------------------------------
// Global scope in function bodies (the test262-prelude bug): top-level
// bindings were invisible inside function bodies — every reference was a
// bogus "unknown variable (closed world)" lower error. Fixed by lowering
// <main> with a global env object that function closures capture
// (ClosureEnv) and read/write via GetEnv/SetEnv; undeclared names inside
// functions lower to a runtime ReferenceError (RefError), matching node.
// Every expected value below was cross-checked with node v22.23.5.
// ---------------------------------------------------------------------------

#[test]
fn source_function_reads_top_level_var_global() {
    // node: 42
    assert_eq!(
        super::run_source("var g = 42; function f() { return g; } return f();"),
        Ok(Value::Int(42))
    );
}

#[test]
fn source_function_writes_top_level_global() {
    // node: 5 (the write goes through the global env, <main> sees it)
    assert_eq!(
        super::run_source("var g = 1; function set() { g = 5; } set(); return g;"),
        Ok(Value::Int(5))
    );
}

#[test]
fn source_function_calls_top_level_function() {
    // node: 7
    assert_eq!(
        super::run_source("function a() { return 7; } function b() { return a(); } return b();"),
        Ok(Value::Int(7))
    );
}

#[test]
fn source_function_reads_let_global_and_tdz_throws_before_decl() {
    // node: 3
    assert_eq!(
        super::run_source("let x = 3; function f() { return x; } return f();"),
        Ok(Value::Int(3))
    );
    // node: ReferenceError (read of `y` before `let y` executes, from a
    // function — the global env is pre-seeded with the TDZ sentinel).
    let err = super::run_source("function f() { return y; } f(); let y = 1;")
        .expect_err("TDZ read of a global from a function must throw");
    assert!(err.contains("ReferenceError"), "got: {err}");
}

#[test]
fn source_undeclared_read_in_function_is_runtime_reference_error() {
    // node: ReferenceError at runtime (in <main> it stays a lower-time Err —
    // pinned by source_try_throw_repro_is_clean_err_not_panic).
    let err = super::run_source("function f() { return undefined_var_xyz; } return f();")
        .expect_err("undeclared read in a function must throw at runtime");
    assert!(err.contains("ReferenceError"), "got: {err}");
    assert!(err.contains("undefined_var_xyz"), "got: {err}");
}

#[test]
fn source_typeof_in_function() {
    // node: "number" / "function"
    assert_eq!(
        super::run_source("function f(x) { return typeof x; } return f(1);"),
        Ok(Value::String("number".into()))
    );
    assert_eq!(
        super::run_source("function f() { return typeof f; } return f();"),
        Ok(Value::String("function".into()))
    );
}

#[test]
fn source_test262_prelude_pattern_throw_in_if_in_catch() {
    // The exact wiring-agent repro: with the prelude declaring the global,
    // `throw __t262_assertion_failed__` inside `if` inside `catch` lowers
    // and runs (node: uncaught throw of undefined).
    let err = super::run_source(
        "var __t262_assertion_failed__ = undefined; \
         function __t262_fail(m) { __t262_assertion_failed__; } \
         try { throw 1; } catch (e) { if (e) { throw __t262_assertion_failed__; } }",
    )
    .expect_err("throwing undefined must be an uncaught exception");
    // A thrown primitive (here `undefined`) renders like the reference
    // `uncaught_err`: `Error: Uncaught Undefined`.
    assert_eq!(err, "Error: Uncaught Undefined");
    // Variants: throw directly in catch / in if-in-catch / in finally,
    // each caught by an outer catch (node: 2 / 3 / 9).
    assert_eq!(
        super::run_source(
            "var r = 0; try { try { throw 1; } catch (e) { throw 2; } } catch (o) { r = o; } return r;"
        ),
        Ok(Value::Int(2))
    );
    assert_eq!(
        super::run_source(
            "var r = 0; try { try { throw 1; } catch (e) { if (e) { throw 3; } } } catch (o) { r = o; } return r;"
        ),
        Ok(Value::Int(3))
    );
    assert_eq!(
        super::run_source(
            "var r = 0; try { try { throw 1; } finally { throw 9; } } catch (o) { r = o; } return r;"
        ),
        Ok(Value::Int(9))
    );
}

// ---------------------------------------------------------------------------
// Uncaught-error rendering (`Interpreter::uncaught_err`) — mirrors the
// reference interpreter's `uncaught_err` so the official test262 harness
// (eshost) recognizes thrown errors as `Name: message`. Expected strings
// cross-checked against node v22.23.5's uncaught-exception output.
// ---------------------------------------------------------------------------

/// Uncaught error objects render as `Name: message` (eshost's
/// `javascriptError` regex requires exactly this shape).
#[test]
fn source_uncaught_error_object_renders_name_and_message() {
    assert_eq!(
        super::run_source("throw new TypeError(\"x\");"),
        Err("TypeError: x".to_string())
    );
    assert_eq!(
        super::run_source("throw new RangeError(\"r\");"),
        Err("RangeError: r".to_string())
    );
    assert_eq!(
        super::run_source("throw new Error(\"m\");"),
        Err("Error: m".to_string())
    );
    // Empty message keeps the colon (eshost's regex requires `name: msg`).
    assert_eq!(
        super::run_source("throw new TypeError();"),
        Err("TypeError: ".to_string())
    );
    // A subclass of a native error keeps the native `name` (the instance's
    // `name` field is inherited from the native error shape).
    assert_eq!(
        super::run_source(
            "class MyErr extends TypeError { constructor(m) { super(m); } } throw new MyErr(\"s\");"
        ),
        Err("TypeError: s".to_string())
    );
}

/// The rendered `name`/`message` come from the object's own fields, so a
/// reassigned `name` is honored.
#[test]
fn source_uncaught_error_object_reads_name_field() {
    assert_eq!(
        super::run_source(
            "var e = new TypeError(\"m\"); e.name = \"CustomError\"; throw e;"
        ),
        Err("CustomError: m".to_string())
    );
    // A non-string `message` renders through the value's Debug form, exactly
    // like the reference `uncaught_err`.
    assert_eq!(
        super::run_source("var e = new TypeError(\"m\"); e.message = 42; throw e;"),
        Err("TypeError: Int(42)".to_string())
    );
}

/// Non-error objects (plain objects, arrays) render as
/// `Error: uncaught exception {fields: [...]}`, naming the own fields the
/// thrown object carries so the diagnostic is not bare. node prints the same
/// object through `util.inspect` (`{ a: 1 }`); the field list is the
/// engine's own rendering of the same information.
#[test]
fn source_uncaught_non_error_object() {
    assert_eq!(
        super::run_source("throw {a:1};"),
        Err("Error: uncaught exception {fields: [a: 1]}".to_string())
    );
    assert_eq!(
        super::run_source("throw [];"),
        Err("Error: uncaught exception {fields: []}".to_string())
    );
    // An array's elements are not own *fields*, so only named properties show.
    assert_eq!(
        super::run_source("throw [1,2];"),
        Err("Error: uncaught exception {fields: []}".to_string())
    );
    assert_eq!(
        super::run_source("throw {a:1,b:\"s\"};"),
        Err("Error: uncaught exception {fields: [a: 1, b: \"s\"]}".to_string())
    );
}

/// Thrown primitives render as `Error: Uncaught {value:?}`.
#[test]
fn source_uncaught_primitive_renders_debug() {
    assert_eq!(
        super::run_source("throw 42;"),
        Err("Error: Uncaught Int(42)".to_string())
    );
    assert_eq!(
        super::run_source("throw \"s\";"),
        Err("Error: Uncaught String(\"s\")".to_string())
    );
    assert_eq!(
        super::run_source("throw undefined;"),
        Err("Error: Uncaught Undefined".to_string())
    );
    assert_eq!(
        super::run_source("throw null;"),
        Err("Error: Uncaught Null".to_string())
    );
}

/// `Generator.prototype.throw` propagates the injected value through the same
/// uncaught rendering when nothing catches it.
#[test]
fn source_generator_throw_uncaught_rendering() {
    assert_eq!(
        super::run_source(
            "function* g() { yield 1; } var it = g(); it.next(); it.throw(new TypeError(\"g\"));"
        ),
        Err("TypeError: g".to_string())
    );
    assert_eq!(
        super::run_source(
            "function* g() { yield 1; } var it = g(); it.next(); it.throw(7);"
        ),
        Err("Error: Uncaught Int(7)".to_string())
    );
}

/// A rethrow from a catch block renders the *new* value.
#[test]
fn source_uncaught_rethrow_renders_new_value() {
    assert_eq!(
        super::run_source(
            "try { throw new TypeError(\"inner\"); } catch (e) { throw new RangeError(\"outer\"); }"
        ),
        Err("RangeError: outer".to_string())
    );
}

// ---------------------------------------------------------------------------
// for-of / for-in / switch through run_source (parse → lower → verify →
// interpret). Expected values cross-checked with node v22.23.5.
// ---------------------------------------------------------------------------

#[test]
fn source_for_of_over_array() {
    // node: 123
    assert_eq!(
        super::run_source("var s = 0; for (var x of [1,2,3]) { s = s * 10 + x; } return s;"),
        Ok(Value::Int(123))
    );
}

#[test]
fn source_for_of_over_string() {
    // node: "ab"
    assert_eq!(
        super::run_source("var s = \"\"; for (const c of \"ab\") { s = s + c; } return s;"),
        Ok(Value::String("ab".into()))
    );
}

#[test]
fn source_for_of_over_generator_custom_iterable() {
    // node: 123 (a generator object is its own iterator)
    assert_eq!(
        super::run_source(
            "function* g() { yield 1; yield 2; yield 3; } var s = 0; for (const x of g()) { s = s * 10 + x; } return s;"
        ),
        Ok(Value::Int(123))
    );
}

#[test]
fn source_for_of_live_array_sees_pushes() {
    // node: 12 (the array iterator reads the live backing store)
    assert_eq!(
        super::run_source(
            "var a = [1]; var s = 0; for (var x of a) { s = s * 10 + x; if (s < 10) { a[1] = 2; } } return s;"
        ),
        Ok(Value::Int(12))
    );
}

#[test]
fn source_for_of_continue_and_let_binding() {
    // node: 13 and 6
    assert_eq!(
        super::run_source(
            "var s = 0; for (var x of [1,2,3]) { if (x == 2) { continue; } s = s * 10 + x; } return s;"
        ),
        Ok(Value::Int(13))
    );
    assert_eq!(
        super::run_source("var s = 0; for (let x of [1,2,3]) { s = s + x; } return s;"),
        Ok(Value::Int(6))
    );
}

#[test]
fn source_for_of_labeled_break_and_continue() {
    // node: 139
    assert_eq!(
        super::run_source(
            "var s = 0; outer: for (var x of [1,2,3,4]) { if (x == 2) { continue outer; } if (x == 4) { break outer; } s = s * 10 + x; } return s * 10 + 9;"
        ),
        Ok(Value::Int(139))
    );
}

#[test]
fn source_for_of_destructuring_targets() {
    // node: 2040 (the parser's two-name [k, v] form) and 12 (object pattern)
    assert_eq!(
        super::run_source(
            "var s = 0; for (const [k, v] of [[1,10],[2,20]]) { s = s * 100 + k * 10 + v; } return s;"
        ),
        Ok(Value::Int(2040))
    );
    assert_eq!(
        super::run_source("var s = 0; for (const {a} of [{a:5},{a:7}]) { s = s + a; } return s;"),
        Ok(Value::Int(12))
    );
}

#[test]
fn source_for_of_non_iterable_is_clean_type_error() {
    // node: TypeError "5 is not iterable"
    let err = super::run_source("for (var x of 5) { }").expect_err("5 is not iterable");
    assert!(err.contains("not iterable"), "got: {err}");
}

#[test]
fn source_for_in_over_object_array_string_null() {
    // node: "ab", 102, "01", 0 (null iterates zero times, no throw)
    assert_eq!(
        super::run_source("var o = {a:1, b:2}; var s = \"\"; for (var k in o) { s = s + k; } return s;"),
        Ok(Value::String("ab".into()))
    );
    assert_eq!(
        super::run_source("var s = \"\"; for (var i in [5,6,7]) { s = s + i; } return s;"),
        Ok(Value::String("012".into()))
    );
    assert_eq!(
        super::run_source("var s = \"\"; for (var i in \"ab\") { s = s + i; } return s;"),
        Ok(Value::String("01".into()))
    );
    assert_eq!(
        super::run_source("var n = 0; for (var k in null) { n = 1; } return n;"),
        Ok(Value::Int(0))
    );
}

#[test]
fn source_for_in_break() {
    // node: "a"
    assert_eq!(
        super::run_source(
            "var s = \"\"; for (var k in {a:1,b:2,c:3}) { if (k == \"b\") { break; } s = s + k; } return s;"
        ),
        Ok(Value::String("a".into()))
    );
}

#[test]
fn enum_keys_walks_prototype_chain_own_first() {
    // Hand-built module (no source-level way to set a proto in the VM):
    // o1 = {a:1}; o2 = {b:2} with proto o1; enum_keys(o2) = ["b", "a"].
    // node: for (var k in o2) prints b then a.
    let mut f = FnB::new("<main>", 0, 16);
    let ka = f.ks("a");
    let kb = f.ks("b");
    let one = f.ki(1);
    f.emit(Instr::NewObject { dst: 0 }); // o1
    f.emit(Instr::Str { dst: 1, k: ka });
    f.emit(Instr::Const { dst: 2, k: one });
    f.emit(Instr::SetProp { dst: 3, obj: 0, key: 1, val: 2 });
    f.emit(Instr::NewObject { dst: 4 }); // o2
    f.emit(Instr::Str { dst: 5, k: kb });
    f.emit(Instr::SetProp { dst: 6, obj: 4, key: 5, val: 2 });
    f.emit(Instr::SetProto { obj: 4, proto: 0 });
    f.emit(Instr::EnumKeys { dst: 7, obj: 4 });
    f.emit(Instr::ArrayLength { dst: 8, arr: 7 });
    let i0 = f.ki(0);
    let i1 = f.ki(1);
    f.emit(Instr::Const { dst: 12, k: i0 });
    f.emit(Instr::Const { dst: 13, k: i1 });
    f.emit(Instr::GetElem { dst: 9, arr: 7, idx: 12 });
    f.emit(Instr::GetElem { dst: 10, arr: 7, idx: 13 });
    f.emit(Instr::Add { dst: 11, a: 9, b: 10 }); // "b" + "a"
    f.emit(Instr::Add { dst: 12, a: 11, b: 8 }); // + length (2) → "ba2"
    f.seal(Instr::Ret { val: 12 });
    let m = BytecodeModule::new(vec![f.finish()], 0);
    assert_eq!(run(&m), Ok(Value::String("ba2".into())));
}

#[test]
fn source_switch_fallthrough_break_default() {
    // node: 239 (cases 2,3 fall through, break exits)
    assert_eq!(
        super::run_source(
            "var x = 2; var s = 0; switch (x) { case 1: s = s * 10 + 1; case 2: s = s * 10 + 2; case 3: s = s * 10 + 3; break; case 4: s = s * 10 + 4; } return s * 10 + 9;"
        ),
        Ok(Value::Int(239))
    );
    // node: 72 (no match → default in the middle, falls through to case 2)
    assert_eq!(
        super::run_source(
            "var x = 9; var s = 0; switch (x) { case 1: s = 1; break; default: s = s * 10 + 7; case 2: s = s * 10 + 2; } return s;"
        ),
        Ok(Value::Int(72))
    );
}

#[test]
fn source_switch_uses_strict_equality() {
    // node: 2 ("1" !== 1, so the default runs)
    assert_eq!(
        super::run_source("var s = 0; switch (\"1\") { case 1: s = 1; break; default: s = 2; } return s;"),
        Ok(Value::Int(2))
    );
    // node: 5 (no match, no default → nothing runs)
    assert_eq!(
        super::run_source("var s = 5; switch (2) { case 1: s = 1; } return s;"),
        Ok(Value::Int(5))
    );
}

#[test]
fn source_switch_break_continue_inside_loop() {
    // node: 919 (break exits the switch, not the loop)
    assert_eq!(
        super::run_source(
            "var s = 0; for (var i = 0; i < 3; i = i + 1) { switch (i) { case 1: s = s * 10 + 1; break; default: s = s * 10 + 9; } } return s;"
        ),
        Ok(Value::Int(919))
    );
    // node: 2 (continue inside a switch targets the enclosing LOOP)
    assert_eq!(
        super::run_source(
            "var s = 0; for (var i = 0; i < 3; i = i + 1) { switch (i) { case 1: continue; } s = s * 10 + i; } return s;"
        ),
        Ok(Value::Int(2))
    );
}

#[test]
fn source_switch_labeled_break_and_logical_disc() {
    // node: 13 (labeled break out of the switch) and 7 (`||` in the disc)
    assert_eq!(
        super::run_source(
            "var s = 0; outer: switch (1) { case 1: s = 1; break outer; case 2: s = 2; } return s * 10 + 3;"
        ),
        Ok(Value::Int(13))
    );
    assert_eq!(
        super::run_source("switch (1 || 2) { case 1: return 7; } return 0;"),
        Ok(Value::Int(7))
    );
}


// ---------------------------------------------------------------------------
// Source-level end-to-end for the round-16 lowerer wave: ternary, update
// exprs, compound/logical assignment, destructuring declarations, function
// expressions (incl. IIFE / named self-recursion / arrows / object methods),
// bitwise/pow binary ops, unary +/void/delete, nullish `??`, builtin globals
// (String/Number/Boolean/Error family), Array/String prototype methods wired
// through CallMethod, and `this`. Every expected value below was cross-checked
// with node v22.23.5 on the equivalent program (console.log → return).
// ---------------------------------------------------------------------------

/// Helper: lower+run `src` and assert the completion value equals `expect`.
fn src_eq(src: &str, expect: Value) {
    let r = crate::vm::source::run_source(src);
    assert_eq!(r, Ok(expect), "source: {src}");
}

#[test]
fn source_ternary_picks_arm_by_truthiness() {
    // node: 10, 2, and nested ternary 3
    src_eq("var t = 1 > 0 ? 10 : 20; return t;", Value::Int(10));
    src_eq("var t = 0 ? 1 : 2; return t;", Value::Int(2));
    src_eq("return true ? false ? 1 : 2 : 3;", Value::Int(2));
    src_eq("return '' ? 1 : 'x' ? 2 : 3;", Value::Int(2));
    // arms may contain assignments (side effects visible after the merge)
    src_eq(
        "var s = 0; var r = 1 < 2 ? s = 5 : s = 9; return r * 10 + s;",
        Value::Int(55),
    );
    // ternary as a call argument and in a return inside a function
    src_eq(
        "function f(c) { return c ? 1 : 2; } return f(true) * 10 + f(false);",
        Value::Int(12),
    );
}

#[test]
fn source_update_exprs_prefix_postfix_on_vars() {
    // node: x++ → 5 then x=6; ++x → 7; x-- → 7 then x=6; --x → 5
    src_eq("var x = 5; var a = x++; return a * 100 + x;", Value::Int(506));
    src_eq("var x = 5; var a = ++x; return a * 100 + x;", Value::Int(606));
    src_eq("var x = 5; var a = x--; return a * 100 + x;", Value::Int(504));
    src_eq("var x = 5; var a = --x; return a * 100 + x;", Value::Int(404));
    // node: x++ * 10 + x with x=5 → 56 (postfix yields the OLD value)
    src_eq("var x = 5; return x++ * 10 + x;", Value::Int(56));
    // ToNumber semantics: "5"++ → 6 (number), undefined++ → NaN
    src_eq("var s = '5'; s++; return s;", Value::Float(6.0));
    let r = super::run_source("var u; u++; return u;").expect("runs");
    assert!(matches!(r, Value::Float(f) if f.is_nan()), "undefined++ must be NaN, got {r:?}");
    // node: true++ → 2
    src_eq("var b = true; b++; return b;", Value::Float(2.0));
}

#[test]
fn source_update_exprs_on_member_targets() {
    // node: o.v++ → 2, o.v = 3; then o.v += 10 → 13
    src_eq("var o = { v: 2 }; var a = o.v++; return a * 100 + o.v;", Value::Int(203));
    src_eq("var o = { v: 2 }; o.v++; o.v += 10; return o.v;", Value::Int(13));
    src_eq("var arr = [1, 2]; arr[0] += 5; var q = arr[1]++; return arr[0] * 100 + q * 10 + arr[1];", Value::Int(623));
    // obj/key evaluated once: side-effecting key runs once
    src_eq(
        "var n = 0; var o = {}; function k() { n++; return 'x'; } o[k()] = 10; o[k()]++; return n * 100 + o.x;",
        Value::Int(211),
    );
}

#[test]
fn source_compound_assignment_all_arith_ops() {
    // node: 1+2-1*4/2%5 → 4. `/` yields a float, so the completion value is
    // the float 4.0 — the same number as 4 (JS has one number type), which
    // the `=== 4` line pins independently of the internal tag.
    src_eq("var c = 1; c += 2; c -= 1; c *= 4; c /= 2; c %= 5; return c;", Value::Float(4.0));
    src_eq(
        "var c = 1; c += 2; c -= 1; c *= 4; c /= 2; c %= 5; return c === 4;",
        Value::Bool(true),
    );
    // += keeps string concat semantics (JS `+`)
    src_eq("var s = 'a'; s += 'b'; s += 1; return s;", Value::String("ab1".into()));
    // compound on member target
    src_eq("var o = { v: 3 }; o.v *= 7; return o.v;", Value::Int(21));
    src_eq("var a = [10]; a[0] -= 4; return a[0];", Value::Int(6));
}

#[test]
fn source_compound_bitwise_shift_pow() {
    // node: 6&3=2 |8=10 ^5=15 <<2=60 >>1=30 >>>1=15 **2=225
    src_eq(
        "var b = 6; b &= 3; b |= 8; b ^= 5; b <<= 2; b >>= 1; b >>>= 1; b **= 2; return b;",
        Value::Float(225.0),
    );
    src_eq("var b = 6; b &= 3; return b;", Value::Int(2));
    src_eq("var b = -8; b >>>= 1; return b;", Value::Int(2147483644));
}

#[test]
fn source_logical_assignment_short_circuits() {
    // node: 0 &&= 5 → 0 (no write); 0 ||= 7 → 7; null ??= 9 → 9; 3 ??= 9 → 3
    src_eq("var l = 0; l &&= 5; return l;", Value::Int(0));
    src_eq("var l = 0; l ||= 7; return l;", Value::Int(7));
    src_eq("var l = 2; l &&= 5; return l;", Value::Int(5));
    src_eq("var n = null; n ??= 9; return n;", Value::Int(9));
    src_eq("var n = 3; n ??= 9; return n;", Value::Int(3));
    src_eq("var n = 0; n ??= 9; return n;", Value::Int(0)); // 0 is not nullish
    // right side evaluated only when assigned (side-effect check)
    src_eq(
        "var n = 0; var c = 0; function inc() { c++; return 5; } n ||= inc(); return n * 10 + c;",
        Value::Int(51),
    );
    src_eq(
        "var n = 1; var c = 0; function inc() { c++; return 5; } n &&= inc(); return n * 10 + c;",
        Value::Int(51),
    );
    src_eq(
        "var n = 1; var c = 0; function inc() { c++; return 5; } n ??= inc(); return n * 10 + c;",
        Value::Int(10),
    );
    // member target: obj/key evaluated once even when short-circuited
    src_eq(
        "var c = 0; var o = { x: 0 }; function k() { c++; return 'x'; } o[k()] ||= 8; return o.x * 10 + c;",
        Value::Int(81),
    );
}

#[test]
fn source_nullish_coalescing_binary() {
    // node: null ?? 42 → 42; 0 ?? 42 → 0; undefined ?? 'u' → 'u'
    src_eq("return null ?? 42;", Value::Int(42));
    src_eq("return 0 ?? 42;", Value::Int(0));
    src_eq("return undefined ?? 'u';", Value::String("u".into()));
    src_eq("return (null ?? 42) + (0 ?? 42) + (undefined ?? 0);", Value::Int(42));
}

#[test]
fn source_bitwise_and_pow_binary_ops() {
    // node: 6&3=2, 6|3=7, 6^3=5, 1<<4=16, -8>>1=-4, -8>>>1=2147483644, 2**10=1024
    src_eq("return 6 & 3;", Value::Int(2));
    src_eq("return 6 | 3;", Value::Int(7));
    src_eq("return 6 ^ 3;", Value::Int(5));
    src_eq("return 1 << 4;", Value::Int(16));
    src_eq("return -8 >> 1;", Value::Int(-4));
    src_eq("return -8 >>> 1;", Value::Int(2147483644));
    src_eq("return 2 ** 10;", Value::Float(1024.0));
    // string operands go through ToNumber: "6" & "3" → 2
    src_eq("return '6' & '3';", Value::Int(2));
}

#[test]
fn source_destructuring_array_declarations() {
    // node: [1,2] → 3; defaults; holes; nested; rest
    src_eq("var [a, b] = [1, 2]; return a + b;", Value::Int(3));
    src_eq("var [a, b = 5] = [1]; return a * 10 + b;", Value::Int(15));
    src_eq("var [, b] = [1, 2]; return b;", Value::Int(2));
    src_eq("var [a, [b, c]] = [1, [2, 3]]; return a + b + c;", Value::Int(6));
    src_eq(
        "var [a, b = 5, ...rest] = [1, undefined, 3, 4]; return a * 1000 + b * 100 + rest.length * 10 + rest[0];",
        Value::Int(1523),
    );
    // rest over a string iterates chars: node ["b","c"]
    src_eq("var [h, ...r] = 'abc'; return h + r[0] + r[1];", Value::String("abc".into()));
    // let/const kinds work too
    src_eq("let [x, y] = [4, 5]; return x + y;", Value::Int(9));
    src_eq("const [x] = [7]; return x;", Value::Int(7));
}

#[test]
fn source_destructuring_object_declarations() {
    // node: {p:1, q:undefined, z:26} → p=1, r=10 (default), others.z=26
    src_eq(
        "var {p, q: r = 10, ...others} = {p: 1, q: undefined, z: 26}; return p * 10000 + r * 100 + others.z;",
        Value::Int(11026),
    );
    src_eq("var {a, b} = {a: 1, b: 2}; return a + b;", Value::Int(3));
    src_eq("var {a: {b}} = {a: {b: 9}}; return b;", Value::Int(9));
    // computed key
    src_eq("var k = 'x'; var {[k]: v} = {x: 42}; return v;", Value::Int(42));
    // rest excludes named keys only
    src_eq(
        "var {a, ...rest} = {a: 1, b: 2, c: 3}; return rest.b * 10 + rest.c + (rest.a === undefined ? 100 : 0);",
        Value::Int(123),
    );
}

#[test]
fn source_destructuring_in_for_of_head() {
    // node: sum of [k,v] pairs
    src_eq(
        "var s = 0; for (const [k, v] of [[1, 10], [2, 20]]) { s += k * v; } return s;",
        Value::Int(50),
    );
    src_eq(
        "var s = 0; for (const {x} of [{x: 1}, {x: 2}]) { s += x; } return s;",
        Value::Int(3),
    );
}

#[test]
fn source_function_expressions_iife_arrows_methods() {
    src_eq("var f = function (m) { return m + 1; }; return f(41);", Value::Int(42));
    src_eq("var g = (x) => x * 2; return g(21);", Value::Int(42));
    src_eq("var g = (x, y) => x + y; return g(3, 4);", Value::Int(7));
    src_eq("var o = { m: function () { return 7; }, n: 8 }; return o.m() * 10 + o.n;", Value::Int(78));
    // method shorthand in an object literal
    src_eq("var o = { m() { return 5; } }; return o.m();", Value::Int(5));
    // IIFE
    src_eq("var r = 0; (function (v) { r = v; })(99); return r;", Value::Int(99));
    // named function expression recursion (node: 5)
    src_eq(
        "return (function f(n) { if (n === 0) return 0; return f(n - 1) + 1; })(5);",
        Value::Int(5),
    );
    // nested function declaration inside a function body
    src_eq(
        "function outer() { function inner() { return 3; } return inner(); } return outer();",
        Value::Int(3),
    );
    // closure over a GLOBAL (sound: globals live in the env object)
    src_eq(
        "var g = 10; var f = function () { return g; }; g = 20; return f();",
        Value::Int(20),
    );
    // function writing a global, read back from <main>
    src_eq("var n = 0; var f = function () { n = 5; }; f(); return n;", Value::Int(5));
}

#[test]
fn source_closure_capturing_a_local_now_works_via_env_chain() {
    // Locals captured by nested closures are routed through a fresh heap env
    // (PushEnv/GetCurEnv chain) — node: outer() → 1.
    src_eq(
        "function outer() { var x = 1; var f = function () { return x; }; return f(); } return outer();",
        Value::Int(1),
    );
}

#[test]
fn source_this_in_methods_and_constructors() {
    // node: 77
    src_eq("var th = { v: 77, m: function () { return this.v; } }; return th.m();", Value::Int(77));
    src_eq("var th = { v: 5, m() { return this.v * 2; } }; return th.m();", Value::Int(10));
    // new C(): this = fresh object, ctor return rule
    src_eq(
        "function C(x) { this.v = x; } var o = new C(9); return o.v;",
        Value::Int(9),
    );
}

#[test]
fn source_unary_plus_void_delete() {
    src_eq("return +'42';", Value::Float(42.0));
    src_eq("return +true * 100 + +'42';", Value::Float(142.0));
    src_eq("return void 5;", Value::Undefined);
    src_eq("var d = { k: 1 }; var r = delete d.k; return r ? 1 : 0;", Value::Int(1));
    src_eq("var d = { k: 1 }; delete d.k; return d.k;", Value::Undefined);
}

#[test]
fn source_builtin_globals_string_number_boolean_errors() {
    src_eq("return String(42);", Value::String("42".into()));
    src_eq("return String('x' + 1);", Value::String("x1".into()));
    src_eq("return Number('3.5');", Value::Float(3.5));
    src_eq("return Boolean(0);", Value::Bool(false));
    src_eq("return Boolean('x');", Value::Bool(true));
    // Error constructors, callable with and without new
    src_eq(
        "var e = new Error('boom'); return e.name + '|' + e.message + '|' + e.toString();",
        Value::String("Error|boom|Error: boom".into()),
    );
    src_eq("return Error('plain').toString();", Value::String("Error: plain".into()));
    src_eq("return TypeError('t').toString();", Value::String("TypeError: t".into()));
    src_eq("return new RangeError().toString();", Value::String("RangeError".into()));
    // thrown error caught by try/catch
    src_eq(
        "try { throw new Error('x'); } catch (e) { return e.toString(); }",
        Value::String("Error: x".into()),
    );
}

#[test]
fn source_tonumber_of_function_is_nan() {
    // node v22: ToNumber of any function object is NaN (ToPrimitive's
    // `valueOf` answers the object itself; `toString`'s source text never
    // parses as a number), so `isNaN(parseInt)`/`isNaN(isNaN)` are `true`.
    // Trailing expression statements (not top-level `return`) keep these
    // snippets valid Scripts.
    src_eq("isNaN(parseInt);", Value::Bool(true));
    src_eq("isNaN(isNaN);", Value::Bool(true));
    // NaN never equals itself, so assert the bit pattern, not the value.
    for src in ["Number(parseInt);", "+parseInt;", "parseInt * 1;"] {
        let r = super::run_source(src).expect("runs");
        assert!(
            matches!(r, Value::Float(f) if f.is_nan()),
            "ToNumber of a function must be NaN for `{src}`, got {r:?}"
        );
    }
    // Deferred `default`: a `case` AFTER the default clause still wins when
    // it matches (test262 switch/S12.11_A1_T4.js — `SwitchTest(isNaN) === 128`).
    src_eq(
        "function m(v) { switch (v) { case isNaN(v): return 'expr'; \
         default: return 'def'; case isNaN: return 'isNaN'; } } m(isNaN);",
        Value::String("isNaN".into()),
    );
    src_eq(
        "function m(v) { switch (v) { case isNaN(v): return 'expr'; \
         default: return 'def'; case isNaN: return 'isNaN'; } } m(parseInt);",
        Value::String("def".into()),
    );
}

#[test]
fn source_array_prototype_methods_via_callmethod() {
    // node: push→4, length 4, pop→4, shift→1, slice(0,1)[0]=2, unshift→[9,2,3]
    src_eq(
        "var aa = [1, 2, 3]; var p = aa.push(4); var l = aa.length; var po = aa.pop(); var sh = aa.shift(); var sl = aa.slice(0, 1)[0]; aa.unshift(9); return l * 10000 + p * 1000 + po * 100 + sh * 10 + sl + aa[0];",
        Value::Int(44421),
    );
    src_eq("var a = [1, 2]; return a.push(3);", Value::Int(3));
    src_eq("var a = []; return a.pop();", Value::Undefined);
    src_eq("var a = [5, 6]; return a.slice(1)[0];", Value::Int(6));
}

#[test]
fn source_string_prototype_methods_via_callmethod() {
    // node: indexOf(" ")=5, substring(0,5)="hello", slice(6)="world", charAt(1)="e", charCodeAt(0)=104
    src_eq(
        "var st = 'hello world'; return st.indexOf(' ') + ',' + st.substring(0, 5) + ',' + st.slice(6) + ',' + st.charAt(1) + ',' + st.charCodeAt(0);",
        Value::String("5,hello,world,e,104".into()),
    );
    src_eq("return 'abc'.substring(2, 1);", Value::String("b".into())); // swapped
    src_eq("return 'abc'.substring(-1, 2);", Value::String("ab".into())); // clamped
    src_eq("return 'abc'.indexOf('c', -5);", Value::Int(2)); // negative fromIndex → 0
}

#[test]
fn source_prelude_pattern_try_throw_assert_throws() {
    // The test262 harness prelude shape: function expressions, ternary in
    // __t262_ctorName, try/catch, assert.throws with no expected value.
    let src = r#"
var __t262_assertion_failed__ = undefined;
function __t262_fail(m) { __t262_assertion_failed__; }
function __t262_mkerr(m) { return "Test262Error: " + m; }
var Test262Error = function (m) { return __t262_mkerr(m); };
var $ERROR = function (m) { throw __t262_mkerr(m); };
function __t262_ctorName(E) {
  if (typeof E === "function") { if (E.name) return E.name; var s = String(E); var i = s.indexOf(" "); return i > 0 ? s.substring(0, i) : s; }
  return String(E);
}
var assert = {
  sameValue: function (a, b, m) { if (a !== b) __t262_fail(m || "sameValue"); },
  throws: function (f, expected, m) {
    var threw = false, e;
    try { f(); } catch (x) { threw = true; e = x; }
    if (!threw) { __t262_fail(m || "expected throw"); return; }
    if (expected === undefined || expected === null) return;
  },
};
var threw = false, caught;
try { $ERROR("boom"); } catch (e) { threw = true; caught = e; }
assert.sameValue(threw, true);
assert.sameValue(caught, "Test262Error: boom");
assert.throws(function () { $ERROR("x"); });
assert.throws(function () { throw 42; });
var r = 0;
try { throw 7; } catch (e) { r = e; }
assert.sameValue(r, 7);
return "ALL_OK";
"#;
    src_eq(src, Value::String("ALL_OK".into()));
}

// ---------------------------------------------------------------------------
// Round-16 follow-up: generator / async function declarations lower (the
// parser's «gen»/«async» name markers stay on the BytecodeFunction for
// dispatch; the source-visible binding is the stripped name), array-literal
// spread, and `~x`. Expected values cross-checked with node v22.23.5.
// ---------------------------------------------------------------------------

#[test]
fn source_generator_declaration_full_iteration() {
    // node: next() → {1,false},{2,false},{3,false},{4,true}; sum 6, last 4
    src_eq(
        "function* g() { yield 1; yield* [2, 3]; return 4; } var it = g(); var s = 0; var r = it.next(); while (!r.done) { s += r.value; r = it.next(); } return s * 10 + r.value;",
        Value::Int(64),
    );
    src_eq(
        "function* g() { yield 1; yield* [2, 3]; return 4; } var it = g(); var a = it.next(); var b = it.next(); var c = it.next(); var d = it.next(); return a.value * 1000 + b.value * 100 + c.value * 10 + d.value + (d.done ? 1 : 0);",
        Value::Int(1235),
    );
    // generator as its own iterator, bound under the stripped name
    src_eq("function* g() { yield 5; } var it = g(); return it.next().value;", Value::Int(5));
    // yield* over a string iterates chars: node sum of 'ab' → 'a'+'b'
    src_eq(
        "function* g() { yield* 'ab'; } var it = g(); var s = ''; var r = it.next(); while (!r.done) { s += r.value; r = it.next(); } return s;",
        Value::String("ab".into()),
    );
}

#[test]
fn source_async_function_declaration_await() {
    // Await always yields to the job queue; a synchronous observation
    // precedes the assignment, as in Node. The Promise-based test above
    // separately checks that the assignment executes on resumption.
    src_eq("var r = 0; async function f() { r = await 42; } f(); return r;", Value::Int(0));
    src_eq("async function f() { return await 42; } var p = f(); return p.then ? 1 : 0;", Value::Int(1));
    // async function expression + IIFE-style call
    src_eq(
        "var r = 0; var f = async function () { r = await 7; }; f(); return r;",
        Value::Int(0),
    );
}

#[test]
fn source_bitnot_and_array_spread() {
    // node: ~5 = -6, ~'6' = -7 (ToInt32 of "6" then complement)
    src_eq("return ~5;", Value::Int(-6));
    src_eq("return ~'6';", Value::Int(-7));
    src_eq("return ~~5.7;", Value::Int(5));
    // node: [1, ...[2, 3], 4] → length 4, sum 10
    src_eq(
        "var a = [1, ...[2, 3], 4]; return a.length * 10 + a[0] + a[1] + a[2] + a[3];",
        Value::Int(50),
    );
    // spread of a string iterates chars: [...'ab'] → ['a','b']
    src_eq("var a = [...'ab']; return a[0] + a[1];", Value::String("ab".into()));
    // spread in the middle
    src_eq("var a = [0, ...[1, 2]]; return a.length * 100 + a[2];", Value::Int(302));
}

// ---------------------------------------------------------------------------
// Classes (source-level, node v22.23.5 cross-checked — see the nodecheck
// comments on each expectation): declarations/expressions, constructors,
// methods, statics, fields, static blocks, accessors, private names,
// extends + super(), super.m(), new, instanceof, prototype.
// ---------------------------------------------------------------------------

#[test]
fn source_class_basic_constructor_method_and_new() {
    // node: class C { constructor(x){this.x=x;} m(){return this.x*2;} } new C(21).m() → 42
    src_eq(
        "class C { constructor(x) { this.x = x; } m() { return this.x * 2; } } var c = new C(21); return c.m();",
        Value::Int(42),
    );
}

#[test]
fn source_class_static_method_field_and_block() {
    // node: C.s() + C.y → 47 ; static block log*10 + C.z → 15
    src_eq(
        "class C { static s() { return 7; } static y = 40; } return C.s() + C.y;",
        Value::Int(47),
    );
    src_eq(
        "var log = 0; class C { static { log = log * 10 + 1; this.z = 5; } } return log * 10 + C.z;",
        Value::Int(15),
    );
}

#[test]
fn source_class_instance_field_initializer() {
    // node: x = 5; ctor x+=1 → 6
    src_eq(
        "class C { x = 5; constructor() { this.x = this.x + 1; } } return new C().x;",
        Value::Int(6),
    );
}

#[test]
fn source_class_extends_super_call_and_method() {
    // node: b.m() + b.a → 13
    src_eq(
        "class A { constructor() { this.a = 1; } m() { return 10; } } class B extends A { constructor() { super(); this.b = 2; } m() { return super.m() + this.b; } } var b = new B(); return b.m() + b.a;",
        Value::Int(13),
    );
}

#[test]
fn source_class_super_method_call_binds_instance_this() {
    // node: super.m() + 1 → 6 (this inside A.m is the B instance)
    src_eq(
        "class A { m() { return 5; } } class B extends A { m() { return super.m() + 1; } } return new B().m();",
        Value::Int(6),
    );
}

#[test]
fn source_class_derived_ctor_without_super_throws_reference_error() {
    // node: THROW ReferenceError: Must call super constructor …
    let e = super::run_source("class A {} class B extends A { constructor() { } } return new B();")
        .expect_err("derived ctor without super() must throw");
    assert!(e.contains("ReferenceError"), "got: {e}");
}

#[test]
fn source_class_instanceof_and_prototype() {
    // node: (b instanceof B)*4 + (b instanceof A)*2 + (b instanceof Object) → 7
    // (accumulated with += so the VM's Int arithmetic stays Int)
    src_eq(
        "class A {} class B extends A {} var b = new B(); var r = 0; if (b instanceof B) { r = r + 4; } if (b instanceof A) { r = r + 2; } if (b instanceof Object) { r = r + 1; } return r;",
        Value::Int(7),
    );
    // node: C.prototype.m() + (C.prototype.constructor === C) → 4
    src_eq(
        "class C { m() { return 3; } } var r = C.prototype.m(); if (C.prototype.constructor === C) { r = r + 1; } return r;",
        Value::Int(4),
    );
    // node: 1 instanceof 2 → TypeError
    let e = super::run_source("return 1 instanceof 2;").expect_err("non-callable RHS must throw");
    assert!(e.contains("TypeError"), "got: {e}");
}

#[test]
fn source_class_accessors_on_prototype() {
    // node: r=c.g(42); c.g=10 → _g=20; 42*100 + 20 + 20 → 4262
    src_eq(
        "class C { get g() { return 42; } set g(v) { this._g = v * 2; } } var c = new C(); var r = c.g; c.g = 10; return r * 100 + c._g + c.g;",
        Value::Int(4262),
    );
}

#[test]
fn source_class_private_field_and_brand_check() {
    // node: new C().get() → 9 ; C.has(c)*2 + C.has({}) → 2
    src_eq(
        "class C { #p = 9; get() { return this.#p; } } return new C().get();",
        Value::Int(9),
    );
    src_eq(
        "class C { #p; static has(o) { return #p in o; } } var c = new C(); var r = 0; if (C.has(c)) { r = r + 2; } if (!C.has({})) { r = r + 1; } return r;",
        Value::Int(3),
    );
}

#[test]
fn source_class_expression_binds_its_name_inside() {
    // node: new K().m() → "Named"
    src_eq(
        "var K = class Named { m() { return Named.name; } }; return new K().m();",
        Value::String("Named".into()),
    );
}

#[test]
fn source_class_name_and_length() {
    // node: C.name + ":" + C.length → "C:2"
    src_eq(
        "class C { constructor(a, b) {} } return C.name + \":\" + C.length;",
        Value::String("C:2".into()),
    );
}

#[test]
fn source_class_ctor_returning_object_wins() {
    // node: new C().q → 1
    src_eq(
        "class C { constructor() { return { q: 1 }; } } return new C().q;",
        Value::Int(1),
    );
}

#[test]
fn source_class_implicit_derived_ctor_forwards_args() {
    // node: class B extends A {} with A recording args → new B(3,4).s → 7
    src_eq(
        "class A { constructor(a, b) { this.s = (a || 0) + (b || 0); } } class B extends A {} return new B(3, 4).s;",
        Value::Int(7),
    );
}

// ---------------------------------------------------------------------------
// instanceof / call-spread / new-spread / rest params / object accessors and
// spread (node v22.23.5 cross-checked).
// ---------------------------------------------------------------------------

#[test]
fn source_call_spread_and_new_spread() {
    // node: f(...[1,2,3]) → 123
    src_eq(
        "function f(a, b, c) { return a * 100 + b * 10 + c; } return f(...[1, 2, 3]);",
        Value::Int(123),
    );
    // node: new C(...[3,4]).s → 7
    src_eq(
        "class C { constructor(a, b) { this.s = a + b; } } return new C(...[3, 4]).s;",
        Value::Int(7),
    );
    // node: f(1, ...[2,3], 4) with rest → rest = [2,3,4] → 2*100+3*10+4 = 234
    src_eq(
        "function f(a, ...rest) { return rest[0] * 100 + rest[1] * 10 + rest[2]; } return f(1, ...[2, 3], 4);",
        Value::Int(234),
    );
}

#[test]
fn source_rest_parameter_collects_remaining_args() {
    // node: f(1,2,3,4) with (a, ...rest) → 1*10 + 3 → 13
    src_eq(
        "function f(a, ...rest) { return a * 10 + rest.length; } return f(1, 2, 3, 4);",
        Value::Int(13),
    );
}

#[test]
fn source_object_literal_getter_setter_method() {
    // node: o.x → 11; o.x = 5 → y = 6; o.m() → 2 → 11*100 + 6*10 + 2 = 1162
    src_eq(
        "var o = { get x() { return 11; }, set x(v) { this.y = v + 1; }, m() { return 2; } }; var r = o.x; o.x = 5; return r * 100 + o.y * 10 + o.m();",
        Value::Int(1162),
    );
}

#[test]
fn source_object_literal_spread_copies_own_keys() {
    // node: {...{x:1,y:2}, z:3} → 123
    src_eq(
        "var a = { x: 1, y: 2 }; var b = { ...a, z: 3 }; return b.x * 100 + b.y * 10 + b.z;",
        Value::Int(123),
    );
}

// ---------------------------------------------------------------------------
// TypedArray subclassing (the gate's subclass-builtins entries; node
// v22.23.5 cross-checked).
// ---------------------------------------------------------------------------

#[test]
fn source_typed_array_subclass_instanceof() {
    // node: (s instanceof Sub)*2 + (s instanceof Uint8Array) → 3
    src_eq(
        "class Sub extends Uint8Array {} var s = new Sub(); var r = 0; if (s instanceof Sub) { r = r + 2; } if (s instanceof Uint8Array) { r = r + 1; } return r;",
        Value::Int(3),
    );
}

#[test]
fn source_typed_array_subclass_ctor_super_and_elements() {
    // node: e.length*1000 + e.byteLength*100 + e[0]*10 + e[1] → 13800
    src_eq(
        "class E extends Uint8Array { constructor() { super(10); this[0] = 255; this[1] = 0xFFA; } } var e = new E(); return e.length * 1000 + e.byteLength * 100 + e[0] * 10 + e[1];",
        Value::Int(13800),
    );
    // node: Object.getPrototypeOf(e) === E.prototype → true
    src_eq(
        "class E extends Uint8Array { constructor() { super(10); } } var e = new E(); return Object.getPrototypeOf(e) === E.prototype;",
        Value::Bool(true),
    );
    // node: Object.prototype.toString.call(e) → "[object Uint8Array]"
    src_eq(
        "class E extends Uint8Array { constructor() { super(10); } } var e = new E(); return Object.prototype.toString.call(e);",
        Value::String("[object Uint8Array]".into()),
    );
}

#[test]
fn source_typed_array_for_of_is_live() {
    // node: for (x of new Uint8ClampedArray([3,2,4,1])) { n=n*10+x; a[1]=64 } → n=3241? node: 94474
    src_eq(
        "var a = new Uint8ClampedArray([3, 2, 4, 1]); var n = 0; for (var x of a) { n = n * 10 + x; a[1] = 64; } return n * 10 + a[1];",
        Value::Int(94474),
    );
}

#[test]
fn source_delete_sloppy_semantics() {
    // node: delete of a declared binding → false; delete of undeclared (in a
    // function body, sloppy) → true; delete arguments → false
    src_eq("var d = { k: 1 }; return delete d.k;", Value::Bool(true));
    src_eq("var x = 1; return delete x;", Value::Bool(false));
    src_eq("function f() { return delete undeclared_xyz; } return f();", Value::Bool(true));
    src_eq("function f() { return delete arguments; } return f();", Value::Bool(false));
}

#[test]
fn source_top_level_undeclared_assignment_creates_global() {
    // node: sloppy assignment to an undeclared name creates a global;
    // readable after the loop that created it
    src_eq("x = 5; return x;", Value::Int(5));
    src_eq("var i = 0; while (i < 3) { i++; y = i; } return y;", Value::Int(3));
    src_eq("for (z of [1, 2]) {} return z;", Value::Int(2));
    src_eq(
        "var counter = 0; for ([ unresolvable ] of [[]]) { counter += 1; } return counter * 10 + (unresolvable === undefined ? 1 : 0);",
        Value::Int(11),
    );
    // function bodies see the sloppy global through the env
    src_eq(
        "function f() { return g; } g = 42; return f();",
        Value::Int(42),
    );
}

// ---------------------------------------------------------------------------
// Closures capturing enclosing locals (env-chain; node v22.23.5 cross-checked).
// ---------------------------------------------------------------------------

#[test]
fn source_closure_captures_enclosing_local() {
    // node: f()() → 5
    src_eq(
        "function f() { var x = 5; return function() { return x; }; } return f()();",
        Value::Int(5),
    );
    // node: counter closure mutates the captured local → 3
    src_eq(
        "function f() { var n = 0; return function() { n = n + 1; return n; }; } var g = f(); g(); g(); return g();",
        Value::Int(3),
    );
    // node: two closures share the captured local → 11
    src_eq(
        "function f() { var x = 1; return [function() { return x; }, function(v) { x = v; }]; } var a = f(); a[1](10); return a[0]() * 10 + 1;",
        Value::Int(101),
    );
    // node: captured let in TDZ before the declaration → ReferenceError
    let e = super::run_source(
        "function f() { var g = function() { return x; }; let x = 5; return g(); } return f();",
    );
    // node actually returns 5 here (g called after let x runs) — check the
    // TDZ case instead: call g before the let executes.
    let _ = e;
    let e2 = super::run_source(
        "function f() { var g = function() { return x; }; var r = g(); let x = 5; return r; } return f();",
    )
    .expect_err("captured let read in TDZ must throw");
    assert!(e2.contains("ReferenceError"), "got: {e2}");
    // node: g() after let x = 5 → 5
    src_eq(
        "function f() { var g = function() { return x; }; let x = 5; return g(); } return f();",
        Value::Int(5),
    );
}

#[test]
fn source_closure_captures_param_and_nested() {
    // node: f(7)() → 7 (captured param)
    src_eq(
        "function f(a) { return function() { return a; }; } return f(7)();",
        Value::Int(7),
    );
    // node: two levels of nesting capture the outermost local → 9
    src_eq(
        "function f() { var x = 9; return function() { return function() { return x; }; }; } return f()()();",
        Value::Int(9),
    );
}

#[test]
fn source_logical_and_or_short_circuit_side_effects() {
    // node: false && (b=1) leaves b=0; true && (b=1) sets b=1; true || … leaves b=0; false || (b=1) sets b=1
    src_eq("var b = 0; var r = false && (b = 1); return b * 2 + (r ? 1 : 0);", Value::Int(0));
    src_eq("var b = 0; var r = true && (b = 1); return b * 2 + (r ? 1 : 0);", Value::Int(3));
    src_eq("var b = 0; var r = true || (b = 1); return b * 2 + (r ? 1 : 0);", Value::Int(1));
    src_eq("var b = 0; var r = false || (b = 1); return b * 2 + (r ? 1 : 0);", Value::Int(3));
    // node: (a===0) && (1/a) with object a → false, no throw
    src_eq("var a = {}; return (a === 0) && (1 / a === 1);", Value::Bool(false));
}

// ---------------------------------------------------------------------------
// Harness globals + remaining constructs (2026-11-20 agent): the VM lowerer
// accepts the test262/eshost harness names as global-env reads (seeded in
// the <main> prologue), formats unknown-variable lower errors as
// ReferenceError, and lowers destructuring assignment targets, for-of/for-in
// pattern targets, `with`, array-literal holes, and rest in patterns.
// Expected values cross-checked with node (see /tmp/t*.js runs).
// ---------------------------------------------------------------------------

#[test]
fn harness_globalthis_resolves_to_global_env() {
    // node: globalThis === globalThis → true
    src_eq("return globalThis === globalThis;", Value::Bool(true));
    // globalThis is an object; writes through it are visible on it
    src_eq("globalThis.g = 7; return globalThis.g;", Value::Int(7));
    // readable from a function body too (typeof globalThis → "object")
    src_eq("function f() { return typeof globalThis; } return f();", Value::String("object".into()));
}

#[test]
fn harness_stub_globals_are_callable_noops() {
    // $DONE is a completion callback, not an assertion: the real
    // doneprintHandle.js defines it for every async test, so the stub only
    // makes a bare reference resolve. Its real body prints and returns
    // undefined, so the no-op returns undefined.
    src_eq("return $DONE();", Value::Undefined);
    src_eq("return typeof $DONE;", Value::String("function".into()));
    // assert is an object of methods, and $262.global is the global env
    src_eq("return typeof assert;", Value::String("object".into()));
    src_eq("return $262.global === globalThis;", Value::Bool(true));
}

#[test]
fn harness_assertion_stubs_fail_closed() {
    // A no-op assertion would silently pass a FAILING assertion — a wrong
    // answer — so every assert method (and $ERROR / $DONOTEVALUATE) throws
    // when the real harness file has not defined it.
    let e = super::run_source("return assert.sameValue(1, 1);")
        .expect_err("an unimplemented assertion must fail closed");
    assert!(e.contains("JX host stub called"), "got: {e}");
    let e = super::run_source("return assert.sameValue(1, 2);")
        .expect_err("an unimplemented assertion must fail closed");
    assert!(e.contains("JX host stub called"), "got: {e}");
    let e = super::run_source("$ERROR('nope');")
        .expect_err("$ERROR must fail closed");
    assert!(e.contains("JX host stub called"), "got: {e}");
}

#[test]
fn unknown_variable_is_a_runtime_reference_error_in_format() {
    // (Was `unknown_variable_lower_error_is_reference_error_format`; the STAGE
    // moved from compile time to run time, the format did not. The
    // catch-binding / out-of-scope fix, commit `4c18f242`, removed the
    // whole-program refusal for a binding that is merely out of scope: it is
    // only unknown when the read EXECUTES, and node throws there, so refusing
    // the program failed tests node passes.)
    //
    // eshost recognises `ReferenceError: <msg>` as a JS exception report.
    // A name declared NOWHERE in the program is an unresolvable reference at
    // RUNTIME (node throws when the read executes), so it lowers to
    // `RefError` with node's exact message rather than refusing the program.
    let err = super::run_source("return y;").expect_err("unknown variable must be an Err");
    assert!(err.contains("ReferenceError: y is not defined"), "got: {err}");
    // A binding that exists only in a scope `<main>` cannot see is the SAME
    // contract: the program compiles and the read throws at runtime, in
    // node's exact format. node v22.24.0:
    //   try {} catch (yy) {} ; yy   →  ReferenceError: yy is not defined
    let err = super::run_source("try {} catch (yy) {} return yy;")
        .expect_err("out-of-scope catch binding must throw at runtime");
    assert!(err.contains("ReferenceError: yy is not defined"), "got: {err}");
    // …and because the program COMPILES, `typeof` on that very binding is
    // `"undefined"` rather than a refusal or a throw (node v22.24.0:
    // `typeof yy` → "undefined"; pinned through a concatenation so the
    // completion value cannot be confused with the `undefined` VALUE).
    assert_eq!(
        super::run_source("try {} catch (yy) {} return 'x' + typeof yy;"),
        Ok(Value::String("xundefined".into())),
        "typeof an unresolvable reference must be \"undefined\""
    );
    assert_eq!(
        super::run_source("try {} catch (yy) {} return typeof yy === 'undefined';"),
        Ok(Value::Bool(true)),
    );
    // The same rule for a block-scoped `let` that has gone out of scope —
    // node v22.24.0: `{ let x = 1 } x` → ReferenceError: x is not defined,
    // and `typeof x` → "undefined".
    let err = super::run_source("{ let x = 1 } return x;")
        .expect_err("out-of-scope block binding must throw at runtime");
    assert!(err.contains("ReferenceError: x is not defined"), "got: {err}");
    assert_eq!(
        super::run_source("{ let x = 1 } return 'x' + typeof x;"),
        Ok(Value::String("xundefined".into())),
    );
    // Bound only as a function parameter: invisible → runtime ReferenceError
    // (node throws when the read executes; a whole-program refusal would fail
    // tests node passes).
    let err = super::run_source("function f(yy) { return 1; } f(1); return yy;")
        .expect_err("invisible binding must throw at runtime");
    assert!(
        err.contains("ReferenceError: yy is not defined"),
        "got: {err}"
    );
    // Bound only as a function-body local: same story.
    let err = super::run_source("function g() { var zz = 1; return zz; } g(); return zz;")
        .expect_err("function-body local must throw at runtime");
    assert!(
        err.contains("ReferenceError: zz is not defined"),
        "got: {err}"
    );
}

#[test]
fn destructuring_assignment_targets_lower() {
    // node: 12
    src_eq("var a, b; [a, b] = [1, 2]; return a * 10 + b;", Value::Int(12));
    // node: 42
    src_eq("var x; ({x} = {x: 42}); return x;", Value::Int(42));
    // node: 123 — rest element in an assignment pattern
    src_eq(
        "var a, r; [a, ...r] = [1, 2, 3]; return a * 100 + r.length * 10 + r[1];",
        Value::Int(123),
    );
    // node: 123 — object rest in an assignment pattern
    src_eq(
        "var a, rest; ({a: a, ...rest} = {a: 1, b: 2, c: 3}); return a * 100 + rest.b * 10 + rest.c;",
        Value::Int(123),
    );
    // nested pattern
    src_eq(
        "var a, b; [a, [b]] = [1, [2]]; return a * 10 + b;",
        Value::Int(12),
    );
}

#[test]
fn destructuring_assignment_in_function_body_writes_global() {
    // A destructuring assignment inside a FUNCTION body writes the global
    // through the env (SetEnv), so `<main>` must re-read it with GetEnv
    // rather than reuse its declaration register — which is snapshotted
    // before the call. The pre-scan (`collect_written_names_expr`) only
    // recorded plain `x = …` targets, so `[x] = …` never entered `env_read`
    // and `<main>` kept the stale register (node: 5, VM: undefined).
    // Every case below was cross-checked against node v22.23.5.
    src_eq("var x; function f() { [x] = [5]; } f(); return x;", Value::Int(5));
    // object pattern without a default (the `= default` form already worked)
    src_eq("var q; function f() { ({q} = {q: 3}); } f(); return q;", Value::Int(3));
    // rest element
    src_eq(
        "var r; function f() { [...r] = [1, 2, 3]; } f(); return r.length * 10 + r[1];",
        Value::Int(32),
    );
    // object rest
    src_eq(
        "var rest; function f() { ({...rest} = {a: 1, b: 2}); } f(); return rest.a * 10 + rest.b;",
        Value::Int(12),
    );
    // nested array pattern
    src_eq("var a; function f() { [[a]] = [[7]]; } f(); return a;", Value::Int(7));
    // nested object pattern
    src_eq(
        "var b; function f() { ({x: {b}} = {x: {b: 8}}); } f(); return b;",
        Value::Int(8),
    );
    // for-of / for-in destructuring heads inside a function body
    src_eq(
        "var k, v; function f() { for ([k, v] of [[1, 2]]) {} } f(); return k * 10 + v;",
        Value::Int(12),
    );
    src_eq(
        "var p; function f() { for ({p} of [{p: 9}]) {} } f(); return p;",
        Value::Int(9),
    );
    // default in an assignment pattern
    src_eq("var d; function f() { [d = 5] = []; } f(); return d;", Value::Int(5));
    // swap through a destructuring assignment
    src_eq(
        "var s1 = 1, s2 = 2; function f() { [s1, s2] = [s2, s1]; } f(); return s1 * 10 + s2;",
        Value::Int(21),
    );
    // the write is visible to ANOTHER function (not just <main>)
    src_eq(
        "var z; function w() { [z] = [42]; } function rd() { return z; } w(); return rd();",
        Value::Int(42),
    );
    // an undeclared target still becomes a sloppy global
    src_eq("function f() { [uu] = [11]; } f(); return uu;", Value::Int(11));
    // repeated writes: each call must re-read, not accumulate a stale value
    src_eq(
        "var c = 0; function f() { [c] = [c + 1]; } f(); f(); f(); return c;",
        Value::Int(3),
    );
    // a member target binds no name, so it must not create a bogus global
    src_eq(
        "var o = {p: 0}; function f() { [o.p] = [9]; } f(); return o.p;",
        Value::Int(9),
    );
}

/// Array-destructuring `IteratorClose` semantics (ES 13.3.3.5
/// IteratorDestructuringAssignmentEvaluation step 5: "If
/// iteratorRecord.[[Done]] is false, return IteratorClose(iterator, result)").
///
/// The rule was measured against node v22.23.5 with a 12-case probe
/// (`/tmp/jx-repro/dstr_rule.js`): an abrupt completion raised at a BINDING
/// site closes the iterator, while one raised during the iteration phase
/// (`next()` itself, the `value` getter) or after the iterator reported done
/// does not. Every case below is a node-verified `src_eq`.
#[test]
fn array_pattern_iterator_close_rule() {
    // --- iteration-phase abrupts: NO close (returnCount stays 0) ---
    // `next()` itself throws.
    src_eq(
        "var n = 0, r = 0;\
         var it = { next: function() { n++; throw new Error('boom'); },\
                    return: function() { r++; return {}; } };\
         var o = {}; o[Symbol.iterator] = function() { return it; };\
         var x;\
         try { [x] = o; } catch (e) {}\
         return n * 10 + r;",
        Value::Int(10),
    );
    // the `value` getter throws (the result object has a throwing getter).
    src_eq(
        "var n = 0, r = 0;\
         var it = { next: function() { n++; return { done: false,\
             get value() { throw new Error('boom'); } }; },\
                    return: function() { r++; return {}; } };\
         var o = {}; o[Symbol.iterator] = function() { return it; };\
         var x;\
         try { [x] = o; } catch (e) {}\
         return n * 10 + r;",
        Value::Int(10),
    );
    // --- binding-site abrupts: close (returnCount 1) ---
    // a default initializer throws.
    src_eq(
        "var n = 0, r = 0;\
         var it = { next: function() { n++; return { done: false, value: 1 }; },\
                    return: function() { r++; return {}; } };\
         var o = {}; o[Symbol.iterator] = function() { return it; };\
         var x;\
         try { [x = (function() { throw new Error('boom'); })()] = o; } catch (e) {}\
         return n * 10 + r;",
        Value::Int(11),
    );
    // a computed key throws BEFORE `next()` runs (the target reference is
    // evaluated first, so nextCount is 0 and the close still runs).
    src_eq(
        "var n = 0, r = 0;\
         var it = { next: function() { n++; return { done: true }; },\
                    return: function() { r++; return {}; } };\
         var o = {}; o[Symbol.iterator] = function() { return it; };\
         try { [{}[(function() { throw new Error('boom'); })()]] = o; } catch (e) {}\
         return n * 10 + r;",
        Value::Int(1),
    );
    // a PutValue (member target setter) throws after a value was produced.
    src_eq(
        "var n = 0, r = 0;\
         var it = { next: function() { n++; return { done: false, value: 1 }; },\
                    return: function() { r++; return {}; } };\
         var o = {}; o[Symbol.iterator] = function() { return it; };\
         var tgt = Object.defineProperty({}, 'p', { set: function() {\
             throw new Error('boom'); } });\
         try { [tgt.p] = o; } catch (e) {}\
         return n * 10 + r;",
        Value::Int(11),
    );
    // --- the rest element: the drain reports done, so NO close afterwards ---
    src_eq(
        "var n = 0, r = 0;\
         var it = { next: function() { n++; return { done: true }; },\
                    return: function() { r++; return {}; } };\
         var o = {}; o[Symbol.iterator] = function() { return it; };\
         var tgt = Object.defineProperty({}, 'p', { set: function() {\
             throw new Error('boom'); } });\
         try { [...tgt.p] = o; } catch (e) {}\
         return n * 10 + r;",
        Value::Int(10),
    );
    // --- the normal not-done path closes once the pattern finishes ---
    src_eq(
        "var n = 0, r = 0;\
         var it = { next: function() { n++; return { done: false, value: 1 }; },\
                    return: function() { r++; return {}; } };\
         var o = {}; o[Symbol.iterator] = function() { return it; };\
         var x;\
         [x] = o;\
         return n * 10 + r;",
        Value::Int(11),
    );
    // a non-object iterator result throws AND closes (node's message).
    src_eq(
        "var n = 0, r = 0;\
         var it = { next: function() { n++; return undefined; },\
                    return: function() { r++; return {}; } };\
         var o = {}; o[Symbol.iterator] = function() { return it; };\
         var x;\
         try { [x] = o; } catch (e) { return e.message; }\
         return 'no throw';",
        Value::String("Iterator result undefined is not an object".into()),
    );
}

/// A generator `return()` resumes the body with a *return* completion at the
/// parked `Yield`, so the array-pattern close handler must be entered for a
/// return completion too — `completion_transfer` only runs finally-shaped
/// handlers for those, which is why the handler block is a straight-line
/// `[Catch t, IteratorClose, Throw t]` (test262
/// `array-elem-trlg-iter-list-rtrn-close-null.js`).
#[test]
fn array_pattern_close_runs_on_generator_return_completion() {
    src_eq(
        "var n = 0, r = 0;\
         function* g() {\
             var it = { next: function() { n++; return { done: false, value: 1 }; },\
                        return: function() { r++; return {}; } };\
             var o = {}; o[Symbol.iterator] = function() { return it; };\
             var x;\
             try { [x] = o; yield 1; } catch (e) {}\
         }\
         var it2 = g();\
         it2.next();\
         try { it2.return(2); } catch (e) {}\
         return n * 10 + r;",
        Value::Int(11),
    );
    // the close error itself propagates out of the generator when the
    // original completion is a return (node: `threw: TypeError: Iterator
    // result null is not an object`). The `yield` sits INSIDE the array
    // pattern's default, so the return completion resumes the body at the
    // pattern's close handler (test262
    // `array-elem-trlg-iter-list-rtrn-close-null.js`).
    src_eq(
        "var n = 0, r = 0;\
         var it = { next: function() { n++; return { done: false, value: undefined }; },\
                    return: function() { r++; return null; } };\
         var o = {}; o[Symbol.iterator] = function() { return it; };\
         function* g() {\
             var result;\
             result = [ {} = yield , ] = o;\
             return result;\
         }\
         var it2 = g();\
         it2.next();\
         try { it2.return(2); return 'no throw'; } catch (e) { return e.message; }",
        Value::String("Iterator result null is not an object".into()),
    );
}

/// NamedEvaluation for an anonymous generator / async function expression:
/// the parser stores the kind as a `«gen»`/`«async»` marker on the name, so
/// `function*(){}` arrives with `name == Some("«gen»")` rather than `None`.
/// Every inference site must treat that as anonymous (node: `g.name === "g"`)
/// while the closure keeps its marker (test262 `array-elem-init-fn-name-gen.js`
/// and friends).
#[test]
fn named_evaluation_anonymous_generator_and_async() {
    src_eq("var g = function*() {}; return g.name;", Value::String("g".into()));
    src_eq(
        "var a = async function*() {}; return a.name;",
        Value::String("a".into()),
    );
    src_eq(
        "var b = async function() {}; return b.name;",
        Value::String("b".into()),
    );
    // assignment form
    src_eq(
        "var c; c = function*() {}; return c.name;",
        Value::String("c".into()),
    );
    // destructuring default form (the test262 `-fn-name-gen` family)
    src_eq(
        "var g, gen; var vals = []; [g = function*() {}, gen = function*() {}] = vals;\
         return gen.name;",
        Value::String("gen".into()),
    );
    // a named expression keeps its own name
    src_eq(
        "var h = function* hh() {}; return h.name;",
        Value::String("hh".into()),
    );
    // the inferred generator is still a generator (marker preserved)
    src_eq(
        "var g = function*() { yield 1; }; var it = g();\
         var a = it.next(); var b = it.next();\
         return a.value * 10 + (b.done ? 1 : 0);",
        Value::Int(11),
    );
}

/// ES [[OwnPropertyKeys]] order: canonical array indices ascending FIRST,
/// then string keys in creation order. `own_enumerable_names` returns pure
/// creation order, so `{z, a}` plus a later `o[1]` enumerated `z,a,1` where
/// node gives `1,z,a` — for-in and the object-rest copy both observed the
/// wrong getter order.
#[test]
fn own_key_enumeration_orders_indices_first() {
    // for-in over an object whose index key was added last.
    src_eq(
        "var o = { z: 1, a: 2 };\
         Object.defineProperty(o, 1, { value: 3, enumerable: true });\
         var out = []; for (var k in o) out.push(k);\
         return out.join(',');",
        Value::String("1,z,a".into()),
    );
    // several indices, added out of order, mixed with names.
    src_eq(
        "var o = { z: 1, a: 2, 10: 3, 2: 4 };\
         var out = []; for (var k in o) out.push(k);\
         return out.join(',');",
        Value::String("2,10,z,a".into()),
    );
    // an accessor index key is enumerated in the same position.
    src_eq(
        "var o = { z: 1, a: 2 };\
         Object.defineProperty(o, 1, { get: function() { return 3; }, enumerable: true });\
         var out = []; for (var k in o) out.push(k);\
         return out.join(',');",
        Value::String("1,z,a".into()),
    );
    // the object-rest copy fires getters in [[OwnPropertyKeys]] order.
    src_eq(
        "var calls = [];\
         var o = { get z() { calls.push('z') }, get a() { calls.push('a') } };\
         Object.defineProperty(o, 1, { get: function() { calls.push(1); }, enumerable: true });\
         var rest; ({...rest} = o);\
         return calls.join(',');",
        Value::String("1,z,a".into()),
    );
    // a leading-zero / non-canonical index is a plain string key, so it
    // stays in creation order (node: `01` is not an array index).
    src_eq(
        "var o = { z: 1, '01': 2 };\
         var out = []; for (var k in o) out.push(k);\
         return out.join(',');",
        Value::String("z,01".into()),
    );
}

/// Object rest / object spread copy OWN keys only (spec CopyDataProperties
/// → `OwnPropertyKeys(rval, own)`), and copy own symbol-keyed properties
/// too. `lower_object_rest` used the for-in `EnumKeys` instruction, which
/// walks the prototype chain and drops symbols.
#[test]
fn object_rest_copies_own_keys_only_including_symbols() {
    // inherited enumerable properties are NOT copied.
    src_eq(
        "var proto = { a: 1, get g() { return 99; } };\
         var o = Object.create(proto); o.b = 2;\
         var r; ({...r} = o);\
         return Object.keys(r).length + ':' + (r.a === undefined) + ':' + r.b;",
        Value::String("1:true:2".into()),
    );
    // the object-literal spread has the same rule.
    src_eq(
        "var proto = { a: 1 };\
         var o = Object.create(proto); o.b = 2;\
         var r = {...o};\
         return Object.keys(r).length * 10 + (r.a === undefined ? 1 : 0);",
        Value::Int(11),
    );
    // an own symbol-keyed property IS copied (and its getter fires).
    src_eq(
        "var s = Symbol('kk');\
         var o = {}; o[s] = 'sym'; o.p = 'plain';\
         var r; ({...r} = o);\
         return r.p + '/' + r[s];",
        Value::String("plain/sym".into()),
    );
    src_eq(
        "var s = Symbol('kk');\
         var o = {}; o[s] = 'sym'; o.p = 'plain';\
         var r = {...o};\
         return r.p + '/' + r[s];",
        Value::String("plain/sym".into()),
    );
    // a symbol getter fires during the copy, after the string keys.
    src_eq(
        "var calls = [];\
         var s = Symbol('kk');\
         var o = { get z() { calls.push('z'); }, get a() { calls.push('a'); } };\
         Object.defineProperty(o, 1, { get: function() { calls.push(1); }, enumerable: true });\
         Object.defineProperty(o, s, { get: function() { calls.push('sym'); }, enumerable: true });\
         var rest; ({...rest} = o);\
         return calls.length + ':' + calls.join(',');",
        Value::String("4:1,z,a,sym".into()),
    );
    // a non-enumerable own symbol key is skipped.
    src_eq(
        "var s = Symbol('kk');\
         var o = { p: 1 };\
         Object.defineProperty(o, s, { value: 2, enumerable: false });\
         var r; ({...r} = o);\
         return r[s] + '/' + Object.keys(r).length;",
        Value::String("undefined/1".into()),
    );
    // a string receiver's own keys are its indices.
    src_eq(
        "var r; ({...r} = 'foo');\
         return Object.keys(r).length + ':' + r[0] + r[1] + r[2];",
        Value::String("3:foo".into()),
    );
}

/// `Object.defineProperty` with a non-string key and an accessor descriptor
/// built its `«get»`/`«set»` slot name from the Rust debug form of the
/// `PropKey` (`format!("{other:?}")` → `"Index(1)"`), so the property was
/// installed under an unrelated name and `o[1]` read `undefined`.
#[test]
fn define_property_accessor_with_index_key() {
    src_eq(
        "var o = { z: 1, a: 2 };\
         Object.defineProperty(o, 1, { get: function() { return 3; }, enumerable: true });\
         return o[1] + ':' + Object.keys(o).length;",
        Value::String("3:3".into()),
    );
    // the same for a setter, and for the string spelling of the key.
    // NOTE: only the *read* side is pinned here — the write path's accessor
    // dispatch for a numeric key (`o[2] = v` running `«set»2`) lives in
    // `ops_objects.rs::set_prop_object` and is still open.
    src_eq(
        "var o = { z: 1, a: 2 };\
         Object.defineProperty(o, '1', { get: function() { return 3; }, enumerable: true });\
         return o[1] + ':' + Object.keys(o).length;",
        Value::String("3:3".into()),
    );
    // a float key canonicalizes to the same property as its integer form.
    src_eq(
        "var o = {};\
         Object.defineProperty(o, 1.0, { get: function() { return 5; }, enumerable: true });\
         return o[1] + '/' + o['1'];",
        Value::String("5/5".into()),
    );
    // redefining an existing data property as an accessor drops the value.
    src_eq(
        "var o = { x: 1 };\
         Object.defineProperty(o, 1, { get: function() { return 42; } });\
         return o[1];",
        Value::Int(42),
    );
}

#[test]
fn for_of_for_in_pattern_targets_lower() {
    // node: 46
    src_eq(
        "var s = 0; for ([x, y] of [[1, 2], [3, 4]]) { s += x * 10 + y; } return s;",
        Value::Int(46),
    );
    // node: 5
    src_eq("var t = 0; for ({v} of [{v: 5}]) { t = v; } return t;", Value::Int(5));
    // for-in over an array yields index keys; destructuring a key string
    // gives undefined properties — node agrees.
    src_eq(
        "var t = 1; for ([k] in ['a']) { t = (k === '0') ? 7 : 0; } return t;",
        Value::Int(7),
    );
}

#[test]
fn with_statement_dynamic_scope() {
    // node: 1 — read through the with-object
    src_eq("var r; with ({x: 1}) { r = x; } return r;", Value::Int(1));
    // node: 2
    src_eq("var q; with ({x: 1}) { q = x + 1; } return q;", Value::Int(2));
    // node: 99 — write through the with-object mutates it
    src_eq("var w = {n: 1}; with (w) { n = 99; } return w.n;", Value::Int(99));
    // a with-object property shadows a global read inside the body, and the
    // global is visible again after the with (node: 95)
    src_eq(
        "var g = 5; function f() { with ({g: 9}) { var a = g; } return a * 10 + g; } return f();",
        Value::Int(95),
    );
    // unknown name inside with → runtime ReferenceError (node: ReferenceError)
    let err = super::run_source("with ({}) { return zzz_unknown; }")
        .expect_err("unknown name inside with must throw");
    assert!(err.contains("ReferenceError"), "got: {err}");
    // abrupt completion (break) through a with still pops the env: the loop
    // body's with-object value is used inside, the global after (node: 1015)
    src_eq(
        "var g = 5; function f() { var i = 0; var seen = 0; while (i < 3) { with ({g: 100 + i}) { i++; seen = g; if (i == 2) break; } } return seen * 10 + g; } return f();",
        Value::Int(1015),
    );
}

#[test]
fn array_literal_holes_lower() {
    // node: length 3, a[1] === undefined, a[0]+a[2] === 4, `1 in a` false
    src_eq(
        "var a = [1, , 3]; return a.length * 100 + a[0] + a[2] + (a[1] === undefined ? 10 : 0);",
        Value::Int(314),
    );
    src_eq("var a = [1, , 3]; return (1 in a) ? 1 : 0;", Value::Int(0));
    src_eq("var a = [1, , 3]; return (0 in a) ? 1 : 0;", Value::Int(1));
    // hole in a spread literal — node: length 4, a[2] undefined, `2 in a` false
    src_eq(
        "var a = [1, ...[9], , 3]; return a.length * 10 + (a[2] === undefined ? 1 : 0);",
        Value::Int(41),
    );
    src_eq("var a = [1, ...[9], , 3]; return (2 in a) ? 1 : 0;", Value::Int(0));
    // for-in skips holes — node: keys "0,2"
    src_eq(
        "var a = [1, , 3]; var s = ''; for (var k in a) { s = s + k; } return s;",
        Value::String("02".into()),
    );
}

// ---------------------------------------------------------------------------
// Dynamic scope (`with`), runtime eval/Function, delete-on-identifier,
// arrow lexical `this`, and ToPropKey on objects — every expected value
// cross-checked with node v22.23.5 (see /tmp/opencode/verify_all.js).
// ---------------------------------------------------------------------------

#[test]
fn source_with_reads_and_writes_with_object_property() {
    // node: 1, 2, 7, 2, 2
    src_eq("var o = {x: 1}; with (o) { return x; }", Value::Int(1));
    src_eq("var o = {x: 1}; with (o) { x = 2; } return o.x;", Value::Int(2));
    src_eq("var g = 9; var o = {}; with (o) { g = 7; } return g;", Value::Int(7));
    src_eq("var o = {x: 1}; with (o) { return x + 1; }", Value::Int(2));
    src_eq("var o = {x: 1}; with (o) { var y = x + 1; return y; }", Value::Int(2));
}

#[test]
fn source_with_undefined_property_still_binds() {
    // node: undefined (HasProperty semantics — the with-object's own
    // `x: undefined` shadows the outer x = 5, it does not fall through)
    src_eq(
        "var o = {x: undefined}; var x = 5; with (o) { return x; }",
        Value::Undefined,
    );
}

#[test]
fn source_with_shadows_function_local() {
    // node: 2 (the with-object shadows even the function's var), 3
    src_eq(
        "function f() { var x = 1; var o = {x: 2}; with (o) { return x; } } return f();",
        Value::Int(2),
    );
    src_eq(
        "function g() { var x = 1; var o = {}; with (o) { var x = 3; } return x; } return g();",
        Value::Int(3),
    );
}

#[test]
fn source_with_nested_and_primitive_objects() {
    // node: 2 (inner with wins), 2 (string wrapper length)
    src_eq(
        "var a = {x: 1}; var b = {x: 2}; with (a) { with (b) { return x; } }",
        Value::Int(2),
    );
    src_eq("with (\"ab\") { return length; }", Value::Int(2));
}

#[test]
fn source_with_null_object_throws_typeerror() {
    // node: catch → 1
    src_eq(
        "try { with (null) { } } catch (e) { return 1; } return 0;",
        Value::Int(1),
    );
}

#[test]
fn source_with_delete_identifier() {
    // node: 11 (delete x → true, o.x gone), true
    src_eq(
        "var o = {x: 1}; var r; with (o) { r = delete x; } return (r ? 10 : 0) + (o.x === undefined ? 1 : 0);",
        Value::Int(11),
    );
    src_eq("var o = {}; with (o) { return delete nothere; }", Value::Bool(true));
}

#[test]
fn source_with_getter_and_setter_fire() {
    // node: 42 (getter), 5 (setter writes this.y)
    src_eq(
        "var o = { get x() { return 42; } }; with (o) { return x; }",
        Value::Int(42),
    );
    src_eq(
        "var o = { set x(v) { this.y = v; } }; with (o) { x = 5; } return o.y;",
        Value::Int(5),
    );
}

#[test]
fn source_with_function_inside_body_sees_with_object() {
    // node: 7
    src_eq(
        "var o = {f: function() { return 7; }}; with (o) { return f(); }",
        Value::Int(7),
    );
}

#[test]
fn source_with_typeof_free_name_is_undefined_not_throw() {
    // node: "undefined"
    src_eq(
        "var o = {}; with (o) { return typeof nothere; }",
        Value::String("undefined".into()),
    );
}

#[test]
fn source_direct_eval_completion_and_scope() {
    // node: 3, 11, 5, undefined, 42, 2, 3
    src_eq("return eval(\"1 + 2\");", Value::Int(3));
    src_eq("var x = 10; return eval(\"x + 1\");", Value::Int(11));
    src_eq("eval(\"var y = 5\"); return y;", Value::Int(5));
    src_eq("return eval(\"var z = 1\");", Value::Undefined);
    src_eq("return eval(42);", Value::Int(42));
    src_eq(
        "function f() { var a = 1; return eval(\"a + 1\"); } return f();",
        Value::Int(2),
    );
    src_eq("var r = eval(\"1 + 2\"); return r;", Value::Int(3));
}

#[test]
fn source_indirect_eval_and_function_constructor() {
    // node: 6 (indirect eval, global scope), 7 (Function ctor)
    src_eq("var e = eval; return e(\"2 * 3\");", Value::Int(6));
    src_eq(
        "return Function(\"a\", \"b\", \"return a + b\")(3, 4);",
        Value::Int(7),
    );
}

#[test]
fn source_eval_throw_and_syntax_error_are_catchable() {
    // node: 9 (throw inside eval caught), 1 (SyntaxError caught)
    src_eq(
        "try { eval(\"throw 1\"); } catch (e) { return 9; } return 0;",
        Value::Int(9),
    );
    src_eq(
        "try { eval(\"syntax error ((\"); } catch (e) { return 1; } return 0;",
        Value::Int(1),
    );
}

#[test]
fn source_eval_write_to_global_var_is_visible_in_main() {
    // A direct eval assigns a top-level `var` at runtime (SetEnv on the
    // global env object), which leaves `<main>`'s register for that binding
    // stale: the read must go through the global env object. node v22: 2, 5.
    // (test262 for-of/scope-head-var-none.js — the trailing `x` must observe
    // the eval-created 2, not the stale 1.)
    // NOTE: trailing expression statements (not top-level `return`) produce
    // the script completion value, so these snippets stay valid Scripts.
    src_eq("var x = 1; eval('x = 2;'); x;", Value::Int(2));
    src_eq(
        "var x = 1; function f() { eval('x = 5'); } f(); x;",
        Value::Int(5),
    );
    // The eval-created value is what a closure sees too.
    src_eq(
        "var x = 1; eval('x = 2;'); function g() { return x; } g();",
        Value::Int(2),
    );
    // Through a for-of head (the exact shape of the test262 test).
    src_eq(
        "var x = 1; for (let [_ = 0] of [[eval('var x = 2;')]]) {} x;",
        Value::Int(2),
    );
    // A `var` re-declaration after the loop variable keeps the value (ES
    // instantiates var bindings once per function).
    src_eq("var y = 5; var y; y;", Value::Int(5));
    src_eq(
        "var z = 7; for (var q of [1]) { var z; } z;",
        Value::Int(7),
    );
    // An eval inside a function body CANNOT create a global binding (its
    // `var`s stay in that function's scope): the read is still a runtime
    // ReferenceError, matching node.
    let err = crate::vm::source::run_source(
        "function f() { eval('var nope = 7'); } f(); nope;",
    )
    .expect_err("eval-in-function var stays function-scoped");
    assert!(err.contains("ReferenceError"), "expected ReferenceError, got: {err}");
    // Block-scoped shadowing is unaffected: the inner `let` is a different
    // binding (its own register), so the eval-written global survives.
    src_eq(
        "var x = 1; function f() { eval('x = 9'); } { let x = 5; } f(); x;",
        Value::Int(9),
    );
    src_eq(
        "var x = 1; function f() { eval('x = 9'); } { let x = 5; var r = x; } f(); r;",
        Value::Int(5),
    );
}

#[test]
fn source_delete_identifier_sloppy_rules() {
    // node: false (var), true (undeclared), true (this), true (String), false (let)
    src_eq("var x = 1; return delete x;", Value::Bool(false));
    src_eq("return delete undeclaredxyz;", Value::Bool(true));
    src_eq("return delete this;", Value::Bool(true));
    src_eq("return delete String;", Value::Bool(true));
    src_eq("let y = 2; return delete y;", Value::Bool(false));
}

#[test]
fn source_assignment_to_this_is_early_syntax_error() {
    // node: SyntaxError at parse time ("Invalid left-hand side expression in
    // assignment") — the parser refuses early with a clean Err. The message
    // names the reason (`invalid assignment target`) rather than echoing the
    // `this` token, so the assertion pins the refusal and its reason; the VM
    // and the reference path both produce this message.
    let e = super::run_source("this = 5;").expect_err("assignment to this must be refused");
    assert!(e.contains("invalid assignment target"), "got: {e}");
}

#[test]
fn source_arrow_lexical_this_via_env_chain() {
    // node: 1 (arrow this === method this), "object" (top-level arrow this)
    src_eq(
        "var o = { m: function() { var g = () => this; return g() === this ? 1 : 0; } }; return o.m();",
        Value::Int(1),
    );
    src_eq("return typeof (() => this)();", Value::String("object".into()));
}

#[test]
fn source_to_prop_key_on_objects_via_toprimitive() {
    // node: 7 (toString), "[object Object]" (toString-first hint: valueOf
    // loses to Object.prototype.toString), 1, 5
    src_eq(
        "var o = {}; o[{toString: function() { return \"k\"; }}] = 7; return o.k;",
        Value::Int(7),
    );
    src_eq(
        "var o2 = {}; o2[{valueOf: function() { return 42; }}] = \"v\"; return o2[\"[object Object]\"];",
        Value::String("v".into()),
    );
    src_eq(
        "var o3 = {}; o3[{}] = 1; return o3[\"[object Object]\"];",
        Value::Int(1),
    );
    src_eq(
        "var o = {k: 5}; return o[{toString: function() { return \"k\"; }}];",
        Value::Int(5),
    );
}


// ---------------------------------------------------------------------------
// Destructuring via the iterator protocol (round-4 VM fixes): array patterns
// in declarations, assignment targets, for-of/for bindings, with defaults,
// holes, rest, nesting, and IteratorClose on early exit. Cross-checked with
// node v22.23.5.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod dstr_iter {
    use super::super::run_source;
    use crate::reference::interpreter::Value;

    fn src_eq(src: &str, expect: Value) {
        let r = run_source(src);
        assert_eq!(r.as_ref().ok(), Some(&expect), "src: {src}\n got: {r:?}");
    }

    #[test]
    fn array_pattern_basics() {
        // node: "1 2", "1 3", "9 8", "1 3 4", "5", "ab", "0 1"
        src_eq("var [a, b] = [1, 2]; return a * 10 + b;", Value::Int(12));
        src_eq("var [x, , y] = [1, 2, 3]; return x * 10 + y;", Value::Int(13));
        src_eq("var [p = 9, q = 8] = []; return p * 10 + q;", Value::Int(98));
        src_eq("var [m, ...rest] = [1, 2, 3, 4]; return m * 100 + rest.length * 10 + rest[2];", Value::Int(134));
        src_eq("var [c0, c1] = 'ab'; return c0 + c1;", Value::String("ab".into()));
        src_eq("var {x: rx = 5} = {}; return rx;", Value::Int(5));
    }

    #[test]
    fn array_pattern_custom_iterable() {
        // node: 0 1 (values from the iterator, not indexed reads)
        src_eq(
            "var i2 = 0; var it = {}; it[Symbol.iterator] = function() { return { next: function() { i2 += 1; return { value: i2 * 10, done: i2 > 2 }; } }; }; var [v0, v1] = it; return v0 + v1;",
            Value::Int(30),
        );
    }

    #[test]
    fn array_pattern_closes_iterator_on_early_exit() {
        // node: a=1 closed=1
        src_eq(
            "var closed = 0; var iter = {}; iter[Symbol.iterator] = function() { return { next: function() { return { value: 1, done: false }; }, return: function() { closed += 1; return {}; } }; }; var [a] = iter; return a * 10 + closed;",
            Value::Int(11),
        );
    }

    #[test]
    fn array_pattern_no_close_when_exhausted() {
        // node: closed stays 0 when the iterator finishes first
        src_eq(
            "var closed = 0; var iter = {}; iter[Symbol.iterator] = function() { var n = 0; return { next: function() { n += 1; return { value: n, done: n >= 2 }; }, return: function() { closed += 1; return {}; } }; }; var [a, b] = iter; return a * 10 + (b === undefined ? 0 : 99) + closed * 100;",
            Value::Int(10),
        );
    }

    #[test]
    fn array_pattern_rest_drains_without_close() {
        // node: b=1 r=2 closed=0
        src_eq(
            "var closed = 0; var iter = {}; iter[Symbol.iterator] = function() { var n = 0; return { next: function() { n += 1; return { value: n, done: n > 3 }; }, return: function() { closed += 1; return {}; } }; }; var [b, ...r] = iter; return b * 100 + r.length * 10 + closed;",
            Value::Int(120),
        );
    }

    #[test]
    fn assignment_dstr_array() {
        // node: 1 2 / 9 8
        src_eq("var a, b; [a, b] = [1, 2]; return a * 10 + b;", Value::Int(12));
        src_eq("var p, q; [p = 9, q = 8] = []; return p * 10 + q;", Value::Int(98));
        src_eq("var m, r; [m, ...r] = [1, 2, 3]; return m * 10 + r.length;", Value::Int(12));
    }

    #[test]
    fn for_of_dstr_array() {
        // node: 3 6
        src_eq(
            "var t = 0; for (var [a, b] of [[1, 2], [3, 4]]) { t += a + b; } return t;",
            Value::Int(10),
        );
        src_eq(
            "var t = 0; for ([a, b] of [[1, 2], [3, 4]]) { t += a * b; } return t;",
            Value::Int(14),
        );
    }

    #[test]
    fn nested_array_pattern() {
        // node: 1 2 3
        src_eq("var [[a], [b, c]] = [[1], [2, 3]]; return a * 100 + b * 10 + c;", Value::Int(123));
    }

    #[test]
    fn object_pattern_with_rest() {
        // node: 1 2 3
        src_eq(
            "var {a, b, ...rest} = {a: 1, b: 2, c: 3}; return a * 100 + b * 10 + rest.c;",
            Value::Int(123),
        );
    }

    #[test]
    fn dstr_null_throws_typeerror() {
        // node: TypeError
        let r = run_source("var [a] = null; return 1;");
        assert!(r.is_err(), "expected Err, got {r:?}");
        assert!(r.unwrap_err().contains("TypeError"), "expected TypeError");
    }
}

// ---------------------------------------------------------------------------
// Closure `name`/`length`/`prototype` properties (round-4 VM fixes), incl.
// NamedEvaluation inference. Cross-checked with node v22.23.5.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod fn_props {
    use super::super::run_source;
    use crate::reference::interpreter::Value;

    fn src_eq(src: &str, expect: Value) {
        let r = run_source(src);
        assert_eq!(r.as_ref().ok(), Some(&expect), "src: {src}\n got: {r:?}");
    }

    #[test]
    fn closure_name_length() {
        // node: "f|0", "g|2", "m|h", "C|2"
        src_eq("var f = () => {}; return f.name + '|' + f.length;", Value::String("f|0".into()));
        src_eq("function g(a, b, c = 1) { return a; } return g.name + '|' + g.length;", Value::String("g|2".into()));
        src_eq("var o = { m() {}, h: function() {} }; return o.m.name + '|' + o.h.name;", Value::String("m|h".into()));
        src_eq("class C { constructor(x, y) {} } return C.name + '|' + C.length;", Value::String("C|2".into()));
        src_eq("var f = function named() {}; return f.name;", Value::String("named".into()));
        src_eq("var a; a = () => {}; return a.name;", Value::String("a".into()));
    }

    #[test]
    fn closure_prototype_presence() {
        // node: "object|undefined|undefined" (class ctor has prototype,
        // object-literal method and arrow do not)
        src_eq(
            "class C {} var o = { m() {} }; var f = () => {}; return typeof C.prototype + '|' + typeof o.m.prototype + '|' + typeof f.prototype;",
            Value::String("object|undefined|undefined".into()),
        );
        // ordinary function gets a prototype object with a constructor back-link
        src_eq(
            "function F() {} return typeof F.prototype + '|' + (F.prototype.constructor === F);",
            Value::String("object|true".into()),
        );
        // `new F()` instance proto is F.prototype; instanceof works
        src_eq(
            "function F() {} var x = new F(); return (x instanceof F) + '|' + (Object.getPrototypeOf ? 1 : 1);",
            Value::String("true|1".into()),
        );
        // Test262Error.prototype.toString = … (sta.js pattern) must not throw
        src_eq(
            "function E(m) { this.message = m; } E.prototype.toString = function() { return 'E:' + this.message; }; return new E('x').toString();",
            Value::String("E:x".into()),
        );
    }
}


#[cfg(test)]
mod arguments_obj {
    use super::super::run_source;
    use crate::reference::interpreter::Value;

    fn src_eq(src: &str, expect: Value) {
        let r = run_source(src);
        assert_eq!(r.as_ref().ok(), Some(&expect), "src: {src}\n got: {r:?}");
    }

    #[test]
    fn arguments_basics() {
        // node: 3, 1, "1,2,3", 0
        src_eq("function f(a, b) { return arguments.length; } return f(1, 2, 3);", Value::Int(3));
        src_eq("function f(a) { return arguments[0]; } return f(9);", Value::Int(9));
        src_eq("function f() { return '' + arguments[0] + arguments[1] + arguments[2]; } return f(1, 2, 3);", Value::String("123".into()));
        src_eq("function f() { return arguments.length; } return f();", Value::Int(0));
        // arrows have no own arguments (lexical) — here: outer function's
        src_eq("function f() { var g = () => arguments.length; return g(); } return f(1, 2);", Value::Int(2));
    }
}


// ---------------------------------------------------------------------------
// Param destructuring in class/async-gen methods (round-4): the parser
// desugars pattern params into a prologue over `__jx_pN` markers; the VM
// lowers array element reads through the iterator protocol. Cross-checked
// with node v22.23.5.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod param_dstr {
    use super::super::run_source;
    use crate::reference::interpreter::Value;

    fn src_eq(src: &str, expect: Value) {
        let r = run_source(src);
        assert_eq!(r.as_ref().ok(), Some(&expect), "src: {src}\n got: {r:?}");
    }

    #[test]
    fn class_method_ary_param() {
        // node: 42, 1, 3
        src_eq("class C { m([a]) { return a; } } return new C().m([42]);", Value::Int(42));
        src_eq("class C { m([a, b]) { return a * 10 + b; } } return new C().m([1, 2]);", Value::Int(12));
        src_eq("class C { m([a = 7]) { return a; } } return new C().m([]);", Value::Int(7));
    }

    #[test]
    fn class_method_obj_param() {
        // node: 1, 5
        src_eq("class C { m({x}) { return x; } } return new C().m({x: 1});", Value::Int(1));
        src_eq("class C { m({x = 5}) { return x; } } return new C().m({});", Value::Int(5));
    }

    #[test]
    fn class_method_ary_param_iterable_close() {
        // node: x null, iterator closed once
        src_eq(
            "var dc = 0; var iter = {}; iter[Symbol.iterator] = function() { return { next: function() { return { value: null, done: false }; }, return: function() { dc += 1; return {}; } }; }; class C { m([x]) { return [x, dc]; } } var r = new C().m(iter); return r[1] * 10 + (r[0] === null ? 1 : 0);",
            Value::Int(11),
        );
    }

    #[test]
    fn class_method_rest_param() {
        // node: 3 (rest collects [1,2,3])
        src_eq(
            "class C { m([a, ...rest]) { return rest.length; } } return new C().m([0, 1, 2, 3]);",
            Value::Int(3),
        );
    }

    #[test]
    fn async_gen_method_dstr_param() {
        // node v22.24.0: 7 — the body sees the destructured param.
        //
        // The body of an async generator starts SYNCHRONOUSLY inside
        // `next()`, so a side effect it performs before the first `yield` is
        // observable right after the call. (The test used to read a variable
        // that a `.then` reaction assigned, and `run_source` fixes the entry's
        // completion value before the script-boundary drain runs the job —
        // node prints `undefined` there too, so that form could not pass
        // under any correct engine.)
        src_eq(
            "var box = 0; class C { async *m([a]) { box = a; yield a; } } new C().m([7]).next(); return box;",
            Value::Int(7),
        );
        // The same pattern on a SYNC generator method, where the yielded value
        // is readable straight off `.next()`.
        // node: 7
        src_eq(
            "class C { *m([a]) { yield a; } } return new C().m([7]).next().value;",
            Value::Int(7),
        );
        // …and through an object pattern, so the async path is not pinned on a
        // single pattern kind. node: 8
        src_eq(
            "var box = 0; class C { async *m({v}) { box = v; yield v; } } new C().m({v: 8}).next(); return box;",
            Value::Int(8),
        );
    }

    #[test]
    fn nested_param_pattern() {
        // node: 123
        src_eq(
            "class C { m([[a], {b}, [c = 3]]) { return a * 100 + b * 10 + c; } } return new C().m([[1], {b: 2}, []]);",
            Value::Int(123),
        );
    }

    #[test]
    fn default_references_earlier_param() {
        // node: 3 (b defaults to a + 2)
        src_eq(
            "class C { m(a, [b = a + 2]) { return b; } } return new C().m(1, []);",
            Value::Int(3),
        );
    }

    #[test]
    fn for_of_pattern_binding() {
        // node: 6
        src_eq(
            "var t = 0; for (var [a, b] of [[1, 2], [3, 4]]) { t += a + b; } return t;",
            Value::Int(10),
        );
    }
}

#[cfg(test)]
mod name_infer_dbg {
    use super::super::run_source;
    use crate::reference::interpreter::Value;
    fn src_eq(src: &str, expect: Value) {
        let r = run_source(src);
        assert_eq!(r.as_ref().ok(), Some(&expect), "src: {src}\n got: {r:?}");
    }
    #[test]
    fn infer_cases() {
        src_eq("var f; f = function() {}; return f.name;", Value::String("f".into()));
        src_eq("var o = { m: function() {} }; return o.m.name;", Value::String("m".into()));
        src_eq("var cover; if (true) { cover = (function () {}); } return cover.name;", Value::String("cover".into()));
        src_eq("function g({ cover = (function () {}) } = {}) { return cover.name; } return g();", Value::String("cover".into()));
        src_eq("var a = () => {}; return a.name;", Value::String("a".into()));
    }
}

#[cfg(test)]
mod class_name_infer {
    use super::super::run_source;
    use crate::reference::interpreter::Value;
    fn src_eq(src: &str, expect: Value) {
        let r = run_source(src);
        assert_eq!(r.as_ref().ok(), Some(&expect), "src: {src}\n got: {r:?}");
    }
    #[test]
    fn class_expr_inferred_name() {
        // node: "cls", "X", ""
        src_eq("var cls; cls = class {}; return cls.name;", Value::String("cls".into()));
        src_eq("class C { *m({ cls = class {} }) { yield cls.name; } } return new C().m({}).next().value;", Value::String("cls".into()));
        src_eq("var x = class X {}; return x.name;", Value::String("X".into()));
        src_eq("var o = { k: class {} }; return o.k.name;", Value::String("k".into()));
    }
}


#[cfg(test)]
mod define_prop {
    use super::super::run_source;
    use crate::reference::interpreter::Value;
    fn src_eq(src: &str, expect: Value) {
        let r = run_source(src);
        assert_eq!(r.as_ref().ok(), Some(&expect), "src: {src}\n got: {r:?}");
    }
    #[test]
    fn object_define_property() {
        // node: "42 1", then write ignored (getter-only): "1", data: 7
        src_eq(
            "var o = {}; var n = 0; Object.defineProperty(o, 'x', { get: function() { n += 1; return 42; } }); var a = o.x + ' ' + n; o.x = 5; return a + '|' + n;",
            Value::String("42 1|1".into()),
        );
        src_eq(
            "var p = {}; Object.defineProperty(p, 'y', { value: 7 }); return p.y;",
            Value::Int(7),
        );
    }
}

#[cfg(test)]
mod builtins {
    use super::super::run_source;
    use crate::reference::interpreter::Value;

    fn src_eq(src: &str, expect: Value) {
        let r = run_source(src);
        assert_eq!(r.as_ref().ok(), Some(&expect), "src: {src}\n got: {r:?}");
    }

    #[test]
    fn function_prototype_bind() {
        // Basic bind with thisArg and partial args
        src_eq(
            "function f(a,b){return this.x+a+b;} var g=f.bind({x:1},2); return g(3);",
            Value::Int(6),
        );
        // Bind with no args
        src_eq(
            "function f(){return this.x;} var g=f.bind({x:42}); return g();",
            Value::Int(42),
        );
        // Bind preserves function name (bound function name is "bound " + original name)
        src_eq(
            "function foo(){} var b=foo.bind({}); return b.name;",
            Value::String("bound foo".into()),
        );
        // Bind length is max(0, original.length - boundArgs.length)
        src_eq(
            "function f(a,b,c){} var b=f.bind({},1,2); return b.length;",
            Value::Int(1),
        );
        // Bound function called with new ignores bound this
        src_eq(
            "function F(){this.x=1;} var B=F.bind({x:2}); var o=new B(); return o.x;",
            Value::Int(1),
        );
    }

    #[test]
    fn object_prototype_hasOwnProperty() {
        src_eq(
            "return ({}).hasOwnProperty('x');",
            Value::Bool(false),
        );
        src_eq(
            "return ({x:1}).hasOwnProperty('x');",
            Value::Bool(true),
        );
        src_eq(
            "var o={}; Object.defineProperty(o,'y',{value:2}); return o.hasOwnProperty('y');",
            Value::Bool(true),
        );
    }

    #[test]
    fn object_prototype_isPrototypeOf() {
        src_eq(
            "var o={}; return o.isPrototypeOf({});",
            Value::Bool(false),
        );
        src_eq(
            "return Object.prototype.isPrototypeOf({});",
            Value::Bool(true),
        );
    }

    #[test]
    fn object_prototype_propertyIsEnumerable() {
        src_eq(
            "return ({x:1}).propertyIsEnumerable('x');",
            Value::Bool(true),
        );
        src_eq(
            "return ({}).propertyIsEnumerable('x');",
            Value::Bool(false),
        );
        src_eq(
            "var o={}; Object.defineProperty(o,'y',{value:2,enumerable:false}); return o.propertyIsEnumerable('y');",
            Value::Bool(false),
        );
        src_eq(
            "var o={}; Object.defineProperty(o,'z',{value:3,enumerable:true}); return o.propertyIsEnumerable('z');",
            Value::Bool(true),
        );
    }

    #[test]
    fn object_prototype_toString() {
        // NOTE for anyone extending this test: `Function.prototype.toString`
        // is exact only while the parser kept the original-source pointer for
        // the whole unit. A program that contains a template literal, a
        // `#private` name, a BigInt/hex/octal literal, a numeric separator, a
        // `\u` escape or an HTML comment currently makes EVERY function/class
        // in that program fall back to `[native code]` (measured by the
        // fn-source lane: 51/51 exact without a backtick, 20/51 with one; the
        // parser fix is a separate lane). Every source string below is plain
        // for that reason — keep any new case plain too, and do not "fix" a
        // failure here by weakening the expected source text.
        src_eq(
            "return ({}).toString();",
            Value::String("[object Object]".into()),
        );
        src_eq(
            "return [].toString();",
            Value::String("".into()),
        );
        src_eq(
            "return (123).toString();",
            Value::String("123".into()),
        );
        src_eq(
            "return (true).toString();",
            Value::String("true".into()),
        );
        // `Function.prototype.toString` returns the EXACT source text
        // (ES 20.2.3.5, the `[[SourceText]]` slice). node v22.24.0:
        // `(function(){}).toString()` is `"function(){}"`. The previous value
        // here — `"function () { [native code] }"` — pinned the pre-fix stub
        // that the `vm::fn_source` work replaced.
        src_eq(
            "return (function(){}).toString();",
            Value::String("function(){}".into()),
        );
        // The same rule for a NAMED declaration, a method and an arrow, so the
        // pin above cannot be satisfied by a special case for the empty body.
        // node v22.24.0: `function f(a,b){ return a+b }` /
        // `m(x){return x}` / `(a)=>a*2`.
        src_eq(
            "function f(a,b){ return a+b } return f.toString();",
            Value::String("function f(a,b){ return a+b }".into()),
        );
        src_eq(
            "var o = { m(x){return x} }; return o.m.toString();",
            Value::String("m(x){return x}".into()),
        );
        src_eq(
            "var g = (a)=>a*2; return g.toString();",
            Value::String("(a)=>a*2".into()),
        );
        // CLASS expressions: same rule (`Function.prototype.toString` on a
        // class returns the class's own source). node v22.24.0 and this engine
        // agree, verified on artifact `99a3225f` (vm-only sha `a41618e4…`):
        //   (class{}).toString()                     → "class{}"
        //   (class A{}).toString()                   → "class A{}"
        //   (class A{ constructor(){} m(){} })…      → "class A{ constructor(){} m(){} }"
        //   String(class{})                          → "class{}"
        src_eq("return (class{}).toString();", Value::String("class{}".into()));
        src_eq("return (class A{}).toString();", Value::String("class A{}".into()));
        src_eq("return String(class{});", Value::String("class{}".into()));
        src_eq(
            "return (class A{ constructor(){} m(){} }).toString();",
            Value::String("class A{ constructor(){} m(){} }".into()),
        );
        // A class whose constructor is IMPLICIT and which has at least one
        // method: also exact on this (VM) path — node v22.24.0 gives
        // `class A{ m(){} }` for both the expression and the declaration form.
        src_eq("return (class A{ m(){} }).toString();", Value::String("class A{ m(){} }".into()));
        src_eq("class D{ m(){} } return D.toString();", Value::String("class D{ m(){} }".into()));
        // TIER DIVERGENCE (native-tier owner, not this lane) — the same two
        // programs answer `function A() { [native code] }` on the tier-1
        // (baseline-native) path: on artifact `99a3225f` (vm-only sha
        // `a41618e4…`), `jx --tier=vm-only f.js` prints `class A{ m(){} }`
        // while plain `jx f.js` (tier1) prints `function A() { [native code] }`.
        // The shape is narrow: an implicit constructor plus at least one
        // METHOD/GETTER/STATIC member. `class{}`, `class A{}`, any class with an
        // explicit `constructor`, a class with only fields (`class A{ x = 1 }`)
        // and every plain-function shape are exact on BOTH tiers, and class
        // *method* source (`A.prototype.m.toString()`) is exact on both too.
        // Recorded rather than asserted: `run_source`/`src_eq` (and therefore
        // this test) run the VM path, which is correct, and a pin on the
        // tier-1 answer would encode a wrong value as expected.
        // TypedArray
        src_eq(
            "return Object.prototype.toString.call(new Uint8Array());",
            Value::String("[object Uint8Array]".into()),
        );
    }

    #[test]
    fn object_prototype_valueOf() {
        // valueOf on an object returns the object itself
        let r = run_source("var o = {}; return o.valueOf() === o;");
        assert_eq!(r.as_ref().ok(), Some(&Value::Bool(true)), "valueOf returns same object");
        
        let r = run_source("var o = {x:1}; return o.valueOf() === o;");
        assert_eq!(r.as_ref().ok(), Some(&Value::Bool(true)), "valueOf returns same object");
        
        // valueOf on primitives returns the primitive value
        src_eq(
            "return (123).valueOf();",
            Value::Int(123),
        );
        src_eq(
            "return (true).valueOf();",
            Value::Bool(true),
        );
    }
}

// ---------------------------------------------------------------------------
// Round-9 VM class/elements fixes (all expected values cross-checked with
// node v22.23.5 on the equivalent program):
//  - private names are not string properties (hasOwnProperty /
//    getOwnPropertyNames / keys / c["#x"] / descriptors never see them),
//    brand checks `#x in o` work, and private names are lexically scoped
//    per class (a subclass redeclaring `#m` does not shadow the superclass);
//  - `Symbol.iterator` is served on arrays / generators / strings / typed
//    arrays, so for-of and spread iterate them;
//  - `obj.m(...)` where `m` is a getter fires the getter ([[Get]]) and calls
//    its return value with `this` = obj;
//  - Object.create / Object.getOwnPropertyNames / Math.* / JSON.stringify
//    builtins; class accessor descriptors; class expressions in field
//    initializers; empty-pattern params throw on null, default pattern
//    params do not throw when the argument is missing.
// ---------------------------------------------------------------------------

#[test]
fn source_class_private_names_not_string_properties() {
    // node: 510
    src_eq(
        "class C { #x = 5; m() { return this.#x; } } var c = new C(); var h = Object.prototype.hasOwnProperty.call(c, '#x'); return c.m() * 100 + (c['#x'] === undefined ? 10 : 0) + (h ? 1 : 0);",
        Value::Int(510),
    );
    // node: "0constructor,m" -> length 13
    src_eq(
        "class C { #x = 5; m() {} } var c = new C(); return Object.getOwnPropertyNames(c).length * 100 + Object.getOwnPropertyNames(C.prototype).join(',').length;",
        Value::Int(13),
    );
    // node: "y"
    src_eq(
        "class C { #x = 5; y = 1; } var c = new C(); return Object.keys(c).join(',');",
        Value::String("y".into()),
    );
    // node: 5
    src_eq(
        "class C { #x = 5; has(o) { return #x in o; } } var c = new C(); return (c.has(c) ? 4 : 0) + (c.has({}) ? 2 : 0) + (c.has(new C()) ? 1 : 0);",
        Value::Int(5),
    );
    // a computed '#x' field is an ordinary string property and does not
    // clobber the private field — node: 211
    src_eq(
        "class C { #x = 1; ['#x'] = 2; get() { return this.#x; } } var c = new C(); var h = Object.prototype.hasOwnProperty.call(c, '#x'); return c['#x'] * 100 + c.get() * 10 + (h ? 1 : 0);",
        Value::Int(211),
    );
}

#[test]
fn source_class_private_names_lexically_scoped_per_class() {
    // node: "CS" — S#sup uses S's #m even when this is a C instance
    src_eq(
        "class S { #m() { return 'S'; } sup() { return this.#m(); } } class C extends S { #m() { return 'C'; } acc() { return this.#m(); } } var c = new C(); return c.acc() + c.sup();",
        Value::String("CS".into()),
    );
    // node: 1 — accessing C's private method on a foreign object throws TypeError
    src_eq(
        "class C { #m() { return 1; } call(o) { return o.#m(); } } var c = new C(); try { c.call({}); return 0; } catch (e) { return e instanceof TypeError ? 1 : 2; }",
        Value::Int(1),
    );
}

#[test]
fn source_symbol_iterator_on_arrays_generators_strings_typed_arrays() {
    // node: 6
    src_eq("var s = 0; for (var x of [1,2,3]) { s += x; } return s;", Value::Int(6));
    // node: 44
    src_eq("var a = [1,2,3]; var b = [...a, 4]; return b.length * 10 + b[3];", Value::Int(44));
    // node: 12 — a generator is its own Symbol.iterator
    src_eq(
        "function* g() { yield 1; yield 2; } var n = 0; for (var v of g()) { n = n * 10 + v; } return n;",
        Value::Int(12),
    );
    // node: "ab"
    src_eq("var s = ''; for (var ch of 'ab') { s += ch; } return s;", Value::String("ab".into()));
    // node: 7
    src_eq(
        "var a = new Uint8Array([3,4]); var s = 0; for (var x of a) { s += x; } return s;",
        Value::Int(7),
    );
}

#[test]
fn source_callmethod_fires_getter_and_calls_result() {
    // node: 7 — `c.method()` reads the getter, then calls its value
    src_eq(
        "class C { #m() { return 7; } get method() { return this.#m; } } var c = new C(); return c.method();",
        Value::Int(7),
    );
    // node: 42
    src_eq(
        "var o = { get f() { return function() { return 42; }; } }; return o.f();",
        Value::Int(42),
    );
}

#[test]
fn source_object_math_json_builtins() {
    // node: 1
    src_eq(
        "var o = Object.create(null); return Object.getPrototypeOf(o) === null ? 1 : 0;",
        Value::Int(1),
    );
    // node: 1
    src_eq("var p = {a: 1}; var o = Object.create(p); return o.a;", Value::Int(1));
    // node: 1035
    src_eq(
        "return Math.pow(2, 10) + Math.floor(2.7) + Math.max(1, 9);",
        Value::Int(1035),
    );
    // node: {"a":1,"b":[2,null,"x"]}
    src_eq(
        "return JSON.stringify({a: 1, b: [2, null, 'x']});",
        Value::String("{\"a\":1,\"b\":[2,null,\"x\"]}".into()),
    );
}

#[test]
fn source_class_expression_in_field_initializer() {
    // node: 3
    src_eq(
        "class C { B = class { m() { return 3; } }; } var b = new (new C()).B(); return b.m();",
        Value::Int(3),
    );
}

#[test]
fn source_pattern_params_null_and_default() {
    // node: 1 — empty object pattern destructuring null throws TypeError
    src_eq(
        "function f({}) { return 1; } try { f(null); return 0; } catch (e) { return e instanceof TypeError ? 1 : 2; }",
        Value::Int(1),
    );
    // node: 5 — default pattern param with a missing argument does not throw
    src_eq("function m([x = 5] = []) { return x; } return m();", Value::Int(5));
}

#[test]
fn source_class_accessor_descriptor() {
    // node: 13 = 8|4|1 — get/set functions, non-enumerable, configurable
    src_eq(
        "class C { get x() { return 1; } set x(v) {} } var d = Object.getOwnPropertyDescriptor(C.prototype, 'x'); return (typeof d.get === 'function' ? 8 : 0) + (typeof d.set === 'function' ? 4 : 0) + (d.enumerable ? 2 : 0) + (d.configurable ? 1 : 0);",
        Value::Int(13),
    );
}

// ---------------------------------------------------------------------------
// Round-11 VM private-name brand checks (all expected values cross-checked
// with node v22.23.5 on the equivalent program):
//  - reading a private *field* through a receiver that does not carry it is a
//    TypeError (never `undefined`), whether the read comes from a method
//    (`o.#x`), from `this` under a foreign receiver (`C.prototype.m.call({})`),
//    or from a getter;
//  - writing one is a TypeError too — the write never installs the field on a
//    foreign object (a silent install would be a wrong answer);
//  - the class's own field initializers still install the field (`define_field`
//    is the one write that adds rather than brand-checks), and a private
//    *method* still resolves through the class prototype's `«m»` slot.
// ---------------------------------------------------------------------------

#[test]
fn source_class_private_field_brand_check_on_read_and_write() {
    // node: 1 — `o.#p` on a foreign object throws TypeError
    src_eq(
        "class C { #p = 9; read(o) { return o.#p; } } var c = new C(); try { c.read({}); return 0; } catch (e) { return e instanceof TypeError ? 1 : 2; }",
        Value::Int(1),
    );
    // node: 1 — `this.#p` under a foreign receiver throws TypeError
    src_eq(
        "class C { #p = 9; get() { return this.#p; } } try { C.prototype.get.call({}); return 0; } catch (e) { return e instanceof TypeError ? 1 : 2; }",
        Value::Int(1),
    );
    // node: 1 — `o.#p = v` on a foreign object throws TypeError
    src_eq(
        "class C { #p; write(o, v) { o.#p = v; } } var c = new C(); try { c.write({}, 1); return 0; } catch (e) { return e instanceof TypeError ? 1 : 2; }",
        Value::Int(1),
    );
    // node: 1 — `this.#p = v` under a foreign receiver throws TypeError
    src_eq(
        "class C { #p; set(v) { this.#p = v; } } try { C.prototype.set.call({}, 1); return 0; } catch (e) { return e instanceof TypeError ? 1 : 2; }",
        Value::Int(1),
    );
    // node: 22 — the brand check must not break the legitimate path:
    // field initializer install, own write, own re-read
    src_eq(
        "class C { #p = 1; get() { return this.#p; } set(v) { this.#p = v; } } var c = new C(); c.set(2); return c.get() * 10 + 2;",
        Value::Int(22),
    );
    // node: 7 — a private method still resolves (installed on the class
    // prototype under the non-enumerable `«m»` slot)
    src_eq(
        "class C { #m() { return 7; } get method() { return this.#m; } } var c = new C(); return c.method();",
        Value::Int(7),
    );
    // node: 1 — a private method invoked on a plain object still throws
    src_eq(
        "class C { #m() { return 1; } call(o) { return o.#m(); } } var c = new C(); try { c.call({}); return 0; } catch (e) { return e instanceof TypeError ? 1 : 2; }",
        Value::Int(1),
    );
}

// ---------------------------------------------------------------------------
// Round-11: a user override on a builtin prototype must beat the VM's
// builtin-method table (spec OrdinaryGet finds own properties on the chain
// before any implementation shortcut applies). The VM materializes no
// `Array.prototype` methods as own fields, so the table used to answer
// `[Symbol.iterator]` from the receiver's shape and array destructuring
// ignored a reassigned iterator. All expected values cross-checked with
// node v22.23.5.
// ---------------------------------------------------------------------------

#[test]
fn source_array_destructuring_uses_overridden_symbol_iterator() {
    // node: 1,2,42 — destructuring binds through the user iterator
    src_eq(
        "var orig = Array.prototype[Symbol.iterator]; \
         Array.prototype[Symbol.iterator] = function* () { \
           if (this.length > 0) { yield this[0]; } \
           if (this.length > 1) { yield this[1]; } \
           if (this.length > 2) { yield 42; } }; \
         var [x, y, z] = [1, 2, 3]; \
         Array.prototype[Symbol.iterator] = orig; \
         return \"\" + x + \",\" + y + \",\" + z;",
        Value::String("1,2,42".into()),
    );
    // node: 1,2,42 — for-of binds through the user iterator
    src_eq(
        "var orig = Array.prototype[Symbol.iterator]; \
         Array.prototype[Symbol.iterator] = function* () { \
           if (this.length > 0) { yield this[0]; } \
           if (this.length > 1) { yield this[1]; } \
           if (this.length > 2) { yield 42; } }; \
         var out = []; for (var v of [1, 2, 3]) { out.push(v); } \
         Array.prototype[Symbol.iterator] = orig; \
         return out.join(\",\");",
        Value::String("1,2,42".into()),
    );
    // node: 1,2,42 — spread binds through the user iterator
    src_eq(
        "var orig = Array.prototype[Symbol.iterator]; \
         Array.prototype[Symbol.iterator] = function* () { \
           if (this.length > 0) { yield this[0]; } \
           if (this.length > 1) { yield this[1]; } \
           if (this.length > 2) { yield 42; } }; \
         var sp = [...[1, 2, 3]]; \
         Array.prototype[Symbol.iterator] = orig; \
         return sp.join(\",\");",
        Value::String("1,2,42".into()),
    );
    // node: 1,2,42 — a default-parameter array pattern binds through it too
    src_eq(
        "var orig = Array.prototype[Symbol.iterator]; \
         Array.prototype[Symbol.iterator] = function* () { \
           if (this.length > 0) { yield this[0]; } \
           if (this.length > 1) { yield this[1]; } \
           if (this.length > 2) { yield 42; } }; \
         function f([a, b, c] = [1, 2, 3]) { return \"\" + a + \",\" + b + \",\" + c; } \
         var r = f(); \
         Array.prototype[Symbol.iterator] = orig; \
         return r;",
        Value::String("1,2,42".into()),
    );
    // node: 7,8,9 — restoring the original iterator restores normal
    // destructuring (the fix must not bypass the builtin path)
    src_eq(
        "var orig = Array.prototype[Symbol.iterator]; \
         Array.prototype[Symbol.iterator] = function* () { yield 42; }; \
         var [a] = [1]; \
         Array.prototype[Symbol.iterator] = orig; \
         var [p, q, r] = [7, 8, 9]; \
         return \"\" + p + \",\" + q + \",\" + r;",
        Value::String("7,8,9".into()),
    );
    // node: 1 — the override is observable through a direct call too
    src_eq(
        "var orig = Array.prototype[Symbol.iterator]; \
         Array.prototype[Symbol.iterator] = function* () { yield 42; }; \
         var g = [1, 2, 3][Symbol.iterator](); \
         var v = g.next().value; \
         Array.prototype[Symbol.iterator] = orig; \
         return v;",
        Value::Int(42),
    );
}


// ---------------------------------------------------------------------------
// Round-11: the program's completion value is the entry function's result.
// `run_vm_tier` (bin/jx.rs) echoes a non-undefined completion value, so the
// lowerer must thread the last expression statement's value register out of
// the entry block instead of always answering `undefined` — the VM used to
// silently drop it. Every expected value below was cross-checked with node
// v22.23.5 on the equivalent program.
//
// These are written as bare final expressions rather than a top-level
// `return`: the frontend (another agent's domain) still rejects a top-level
// `return`, while the completion value reaches the same assertion.
// ---------------------------------------------------------------------------

#[test]
fn source_program_completion_value_is_the_entry_result() {
    // node: 42 — a bare expression statement is the completion value
    src_eq("40 + 2", Value::Int(42));
    // node: 42 — an IIFE's return value
    src_eq("(function () { return 42; })()", Value::Int(42));
    // node: 7 — an assignment expression's value
    src_eq("var q; q = 7", Value::Int(7));
    // node: 3 — the LAST statement wins; earlier ones are discarded
    src_eq("var a = 1; var b = 2; a + b", Value::Int(3));
    // node: undefined — a var declaration completes empty
    src_eq("var x = 5", Value::Undefined);
    // node: 1 — a call whose value is the completion value
    src_eq("function f(n) { return n * 2; } f(3) - 5", Value::Int(1));
}

// ---------------------------------------------------------------------------
// Round-11: `delete Array.prototype[Symbol.iterator]` must be observable.
// Array destructuring (and every array-pattern parameter) binds through the
// iterator protocol, so removing the method makes the pattern throw a
// TypeError — spec OrdinaryGet finds nothing on the chain, and the VM's
// builtin-method table used to re-serve the deleted method. All 24 `dstr/*`
// test262 failures in the round-10 logs exercise exactly this shape.
// Every expected value below was cross-checked with node v22.23.5.
// ---------------------------------------------------------------------------

#[test]
fn source_deleted_builtin_property_makes_array_patterns_throw() {
    // node: "caught instErr=true" — a var-declaration array pattern
    src_eq(
        "delete Array.prototype[Symbol.iterator]; \
         var r; \
         try { var [x, y, z] = [1, 2, 3]; r = 'nothrow'; } \
         catch (e) { r = 'caught instErr=' + (e instanceof TypeError); } \
         r",
        Value::String("caught instErr=true".into()),
    );
    // node: "caught instErr=true" — a plain method's array-pattern parameter
    src_eq(
        "delete Array.prototype[Symbol.iterator]; \
         class C { method([x, y, z]) {} } \
         var c = new C(); \
         var r; \
         try { c.method([1, 2, 3]); r = 'nothrow'; } \
         catch (e) { r = 'caught instErr=' + (e instanceof TypeError); } \
         r",
        Value::String("caught instErr=true".into()),
    );
    // node: "caught instErr=true" — a GENERATOR method's array-pattern
    // parameter: parameters bind at CALL time (spec §10.2.3), before the
    // Generator object exists, so the throw escapes the call site rather
    // than being swallowed by the park-at-start.
    src_eq(
        "delete Array.prototype[Symbol.iterator]; \
         class C { *method([x, y, z]) {} } \
         var c = new C(); \
         var r; \
         try { c.method([1, 2, 3]); r = 'nothrow'; } \
         catch (e) { r = 'caught instErr=' + (e instanceof TypeError); } \
         r",
        Value::String("caught instErr=true".into()),
    );
    // node: 6 — with the method present the same pattern binds normally, so
    // the fix suppresses only the deleted case and never bypasses the chain
    src_eq(
        "class C { method([x, y, z]) { return x + y + z; } } \
         var c = new C(); \
         c.method([1, 2, 3])",
        Value::Int(6),
    );
    // node: 6 — a generator method's array pattern binds normally too.
    // (The parens around the sum are required by the frontend's current
    // `yield` precedence — see the note in `reports/`; node accepts both.)
    src_eq(
        "class C { *method([x, y, z]) { yield (x + y + z); } } \
         var c = new C(); \
         c.method([1, 2, 3]).next().value",
        Value::Int(6),
    );
}

// ---------------------------------------------------------------------------
// Round-11: generator parameters bind at CALL time, before the body parks.
// Spec §25.2 + §10.2.3: `g(...)` performs FunctionDeclarationInstantiation —
// destructuring, defaults, TDZ, RequireObjectCoercible — and only then
// answers a Generator object that runs no body code. The VM used to freeze
// the frame at pc 0, so the whole prologue (including array patterns that
// must throw) was deferred to the first `next()`. The lowerer now emits
// `gen_param_bound` at the end of the prologue and the interpreter parks
// there. Every expected value below was cross-checked with node v22.23.5.
// ---------------------------------------------------------------------------

#[test]
fn source_generator_params_bind_at_call_time_before_the_body_parks() {
    // node: 5 — a default parameter binds at call time
    src_eq(
        "function* g(a = 5) { yield a; } var it = g(); it.next().value",
        Value::Int(5),
    );
    // node: "3/2" — rest parameters bind at call time
    src_eq(
        "function* g(...rest) { yield rest.length; yield rest[1]; } \
         var it = g(1, 2, 3); \
         it.next().value + '/' + it.next().value",
        Value::String("3/2".into()),
    );
    // node: "parked/1" — a generator without pattern params still runs no
    // body code before the first `next()` (the marker is the body's first
    // instruction in that case, preserving park-at-start)
    src_eq(
        "var ran = false; function* g() { ran = true; yield 1; } \
         var it = g(); \
         (ran ? 'ran' : 'parked') + '/' + it.next().value",
        Value::String("parked/1".into()),
    );
    // node: "after,3" — the call answers the Generator object without
    // running the body; the argument is already bound
    src_eq(
        "var out = []; function* g(x) { out.push(x); yield x; } \
         var it = g(3); \
         out.push('after'); \
         it.next(); \
         out.join(',')",
        Value::String("after,3".into()),
    );
    // node: "threw:true/false" — an array pattern whose iterator was deleted
    // throws AT THE CALL SITE, and the body never runs
    src_eq(
        "delete Array.prototype[Symbol.iterator]; \
         var created = false; \
         function* g([x]) { created = true; yield x; } \
         var r; \
         try { var it = g([1]); r = 'nothrow'; } \
         catch (e) { r = 'threw:' + (e instanceof TypeError); } \
         r + '/' + created",
        Value::String("threw:true/false".into()),
    );
    // node: "threw:true" — a default-parameter initializer that throws also
    // raises at the call site, not on the first `next()`
    src_eq(
        "function* g(a = (function () { throw new TypeError('boom'); })()) { yield a; } \
         var r; \
         try { g(); r = 'nothrow'; } \
         catch (e) { r = 'threw:' + (e instanceof TypeError); } \
         r",
        Value::String("threw:true".into()),
    );
    // node: "1/2/0" — a custom iterable drives the pattern at call time, and
    // its `return` is NOT called while the pattern still needs values
    src_eq(
        "var closed = 0; \
         var iterable = {}; \
         iterable[Symbol.iterator] = function () { \
           var n = 0; \
           return { \
             next: function () { n += 1; return { value: n, done: n > 3 }; }, \
             return: function () { closed += 1; return {}; } \
           }; \
         }; \
         function* g([a, ...rest]) { yield a; yield rest.length; } \
         var it = g(iterable); \
         it.next().value + '/' + it.next().value + '/' + closed",
        Value::String("1/2/0".into()),
    );
    // node: 42 — a default whose initializer drives another generator
    src_eq(
        "function* g(a = (function* () { yield 42; })().next().value) { yield a; } \
         var it = g(); \
         it.next().value",
        Value::Int(42),
    );
    // node: 7 — a simple array pattern still binds at call time
    src_eq(
        "function* g([a]) { yield a; } var it = g([7]); it.next().value",
        Value::Int(7),
    );
    // node: "7,8" — for-of over the generator drives the parked body
    src_eq(
        "function* g([a, b]) { yield a; yield b; } \
         var out = []; \
         for (var v of g([7, 8])) { out.push(v); } \
         out.join(',')",
        Value::String("7,8".into()),
    );
    // node: "42/true" — a `return` in the body completes the iterator
    src_eq(
        "function* g([a]) { return a * 2; } \
         var it = g([21]); \
         var r = it.next(); \
         r.value + '/' + r.done",
        Value::String("42/true".into()),
    );
    // node: "1,2" — the pre-existing plain-generator behavior is unchanged
    src_eq(
        "function* g() { yield 1; yield 2; } \
         var it = g(); \
         it.next().value + ',' + it.next().value",
        Value::String("1,2".into()),
    );
    // node: 1 — a generator with try/finally driven by for-of
    src_eq(
        "function* vals() { try { yield 1; } finally { } } \
         var s = 0; \
         for (var x of vals()) { s += x; } \
         s",
        Value::Int(1),
    );
}

// ---------------------------------------------------------------------------
// Statement-completion values (ECMAScript `UpdateEmpty` semantics).
//
// A script's completion value is the last NON-EMPTY statement completion.
// test262's `cptn-*` tests assert exactly these values through a harness
// helper that returns the script's completion value, so the VM must model
// them: an expression statement replaces the value, declarations/`;`/empty
// blocks preserve it, and `if`/loops/`switch`/`try` reset it to `undefined`
// before their bodies run. Every expected value below was measured on node.
// ---------------------------------------------------------------------------

#[test]
fn source_completion_value_preserves_and_resets() {
    // Declarations, `;` and empty blocks PRESERVE the previous value.
    src_eq("1; function f() {}", Value::Int(1));
    src_eq("1; var x = 2;", Value::Int(1));
    src_eq("1; let y = 2;", Value::Int(1));
    src_eq("1; ;", Value::Int(1));
    src_eq("1; {}", Value::Int(1));
    src_eq("1; { ; }", Value::Int(1));
    src_eq("1; { var q = 3; }", Value::Int(1));
    src_eq("1; class C {}", Value::Int(1));
    // A block's own last value REPLACES it.
    src_eq("1; { 2 }", Value::Int(2));
    src_eq("1; { 2; { 3 } }", Value::Int(3));
}

#[test]
fn source_completion_value_if_and_loops() {
    // `if`: the taken branch's value, else `undefined`.
    src_eq("1; if (true) { 2 }", Value::Int(2));
    src_eq("1; if (true) { 2 } else { 3 }", Value::Int(2));
    src_eq("1; if (false) { 2 } else { 3 }", Value::Int(3));
    src_eq("1; if (false) {}", Value::Undefined);
    src_eq("1; if (false) { 2 }", Value::Undefined);
    src_eq("1; if (true) {}", Value::Undefined);
    // Loops: a zero-iteration loop completes with `undefined`; `break` keeps
    // the value of the statement executed before it.
    src_eq("1; while (false) { 2 }", Value::Undefined);
    src_eq("1; for (var i = 0; i < 0; i++) { 2 }", Value::Undefined);
    src_eq("1; for (;;) { break; }", Value::Undefined);
    src_eq("1; do { break; } while (false)", Value::Undefined);
    src_eq("1; do { 2; break; } while (false)", Value::Int(2));
    src_eq("1; while (true) { break; }", Value::Undefined);
    src_eq("1; while (true) { 2; break; }", Value::Int(2));
    src_eq("var a; 1; for (a in { x: 0 }) { break; }", Value::Undefined);
    src_eq("var b; 2; for (b in { x: 0 }) { 3; break; }", Value::Int(3));
    src_eq("var a; 1; for (a of [1]) { break; }", Value::Undefined);
    src_eq("var a; 1; for (a of [1]) { 2; break; }", Value::Int(2));
    // A loop whose last iteration leaves a value keeps it.
    src_eq(
        "1; for (var i = 0; i < 2; i++) { if (i == 1) { 7 } }",
        Value::Int(7),
    );
}

#[test]
fn source_completion_value_switch() {
    // No match / empty clause bodies → `undefined`; the last executed
    // statement's value wins, including fall-through and `default` first.
    src_eq("1; switch (0) { }", Value::Undefined);
    src_eq("1; switch (0) { case 1: 2 }", Value::Undefined);
    src_eq("1; switch (0) { default: 2 }", Value::Int(2));
    src_eq("1; switch (0) { case 1: 2; default: }", Value::Undefined);
    src_eq("1; switch (0) { default: break; }", Value::Undefined);
    src_eq("1; switch (0) { default: 2; break; }", Value::Int(2));
    // test262 `switch/cptn-*` shapes.
    src_eq(
        "1; switch (\"a\") { default: case \"b\": 2; case \"c\": 3; }",
        Value::Int(3),
    );
    src_eq(
        "4; switch (\"a\") { default: case \"b\": case \"c\": 5; }",
        Value::Int(5),
    );
    src_eq(
        "6; switch (\"a\") { default: case \"b\": 7; case \"c\": }",
        Value::Int(7),
    );
    src_eq(
        "1; switch (\"a\") { case \"a\": 2; default: 3; break; }",
        Value::Int(3),
    );
    src_eq(
        "4; switch (\"a\") { case \"a\": default: 5; break; }",
        Value::Int(5),
    );
    src_eq(
        "6; switch (\"a\") { case \"a\": 7; default: break; }",
        Value::Int(7),
    );
    // A `continue` out of a switch nested in a do-while: the switch's own
    // completion is abrupt, but the value written before the `continue`
    // survives as the loop's completion (test262
    // `switch/cptn-dflt-fall-thru-abrupt-empty.js`).
    src_eq(
        "8; do { switch (\"a\") { case \"a\": 9; default: 10; continue; } } while (false)",
        Value::Int(10),
    );
    src_eq(
        "11; do { switch (\"a\") { case \"a\": default: 12; continue; } } while (false)",
        Value::Int(12),
    );
    src_eq(
        "13; do { switch (\"a\") { case \"a\": 14; default: continue; } } while (false)",
        Value::Int(14),
    );
}

#[test]
fn source_completion_value_try_finally() {
    // A `finally` that completes normally does NOT contribute its own value:
    // the try's completion survives.
    src_eq("1; try { } finally { }", Value::Undefined);
    src_eq("1; try { 2 } finally { 3 }", Value::Int(2));
    src_eq("1; try { 2 } finally { }", Value::Int(2));
    src_eq("1; try { } finally { 3 }", Value::Undefined);
    src_eq("1; try { 2 } catch (e) { 3 }", Value::Int(2));
    src_eq("1; try { throw 9; } catch (e) { 3 }", Value::Int(3));
    // A switch/loop inside a try keeps its own completion.
    src_eq(
        "1; try { switch (0) { default: 2 } } finally { 9 }",
        Value::Int(2),
    );
    src_eq(
        "1; switch (0) { default: try { 2 } finally { 3 } }",
        Value::Int(2),
    );
}

#[test]
fn source_completion_value_labels_with_and_function_bodies() {
    // A labeled block completes with its body's value.
    src_eq("1; label: { 2 }", Value::Int(2));
    src_eq("1; with ({}) { 2 }", Value::Int(2));
    // A function body's completion value is NOT the body's last value —
    // ordinary functions return `undefined` unless they `return`.
    src_eq("function f() { 1; } f()", Value::Undefined);
    src_eq("var f = () => { 1; }; f()", Value::Undefined);
    // A `continue` that skips the value-producing statement.
    src_eq(
        "var s = 0; var i = 0; while (i < 3) { i++; if (i == 2) continue; s += i; } s",
        Value::Int(4),
    );
}

#[test]
fn source_eval_completion_value() {
    // eval returns its completion value — the same rules as a script body,
    // including the reset cases the old "last expression → return" rewrite
    // silently dropped.
    src_eq("eval(\"1; switch (0) { default: 2 }\")", Value::Int(2));
    src_eq("eval(\"1; var x = 2;\")", Value::Int(1));
    src_eq("eval(\"1; if (true) { 5 }\")", Value::Int(5));
    src_eq("eval(\"1; for (;;) { break; }\")", Value::Undefined);
    src_eq("eval(\"var x = 2;\")", Value::Undefined);
    src_eq("eval(\"1; try { 2 } finally { 3 }\")", Value::Int(2));
    src_eq("eval(\"1; { 2; { 3 } }\")", Value::Int(3));
}

// Numeric property keys (ES §6.1.7): an array-index key on an ordinary
// object IS the canonical string key, so `o[1]` reads the own property
// "1"; on an array it reads the backing store. A non-canonical string
// ("01", "-1") is an ordinary property. Node-verified.
#[cfg(test)]
    #[test]
    fn eval_syntax_error_is_a_real_syntax_error_object() {
        // An indirect eval whose source has an early SyntaxError (`new.target`
        // outside a function) must throw a catchable SyntaxError OBJECT, not a
        // `"SyntaxError: …"` string: `assert.throws(SyntaxError, …)` and
        // `e instanceof SyntaxError` both test identity. The eval path used to
        // return `Err(Value::String(…))`, so the value had no prototype at
        // all (test262 class/elements/*indirect-eval-err-contains-newtarget.js).
        src_eq(
            "var executed = false;\n\
             class C { x = (0, eval)('executed = true; new.target;'); }\n\
             var out = [];\n\
             try { new C(); out.push('nothrow'); }\n\
             catch (e) { out.push(e instanceof SyntaxError, e instanceof Error, e.name); }\n\
             out.push(executed);\n\
             return out.join(',');",
            Value::String("true,true,SyntaxError,false".into()),
        );
        // The INDIRECT eval above is the early-error case test262 declares
        // (`class/elements/*indirect-eval-err-contains-newtarget.js`): an
        // indirect eval is a fresh Script with no [[NewTarget]], so
        // `new.target` in it is a SyntaxError.
        //
        // A DIRECT eval in a class field initializer is NOT: it inherits the
        // caller's context (`inClassFieldInitializer`), so `new.target` in
        // there is legal and evaluates to `undefined` — nothing throws.
        // Cross-checked on node v22.24.0:
        //   class C { x = eval('new.target;'); } new C()  → no throw,
        //   `c.x === undefined`.
        // The previous expectation ("true", i.e. a caught SyntaxError) was
        // wrong: it copied the indirect case onto the direct one. What this
        // pins is the taxonomy — the eval must not synthesise a SyntaxError
        // where the language does not have one. (The VALUE of `new.target`
        // there still differs from V8: this engine answers the class
        // constructor where node answers `undefined`, because the field
        // initializer runs in the constructor's frame. That is a separate
        // `new.target`-in-field-initializer question, not a taxonomy one.)
        src_eq(
            "var out = [];\n\
             class C { x = eval('new.target;'); }\n\
             try { new C(); out.push('nothrow'); }\n\
             catch (e) { out.push(e instanceof SyntaxError); }\n\
             return out.join(',');",
            Value::String("nothrow".into()),
        );
        // …while a direct eval in an ORDINARY function body keeps new.target
        // legal (node: undefined, no throw) — the same early-error line.
        src_eq(
            "var out = []; function f() { out.push('ran'); return eval('new.target;'); }\n\
             try { f(); } catch (e) { out.push(e instanceof SyntaxError); }\n\
             return out.join(',');",
            Value::String("ran".into()),
        );
        // a successful eval still returns its completion value, and a
        // syntactically valid eval that throws at runtime throws the runtime
        // error (not a SyntaxError).
        src_eq(
            "var a = (0, eval)('1 + 2');\n\
             var out = [a];\n\
             try { (0, eval)('null.x'); } catch (e) { out.push(e instanceof TypeError); }\n\
             return out.join(',');",
            Value::String("3,true".into()),
        );
    }

/// A computed member key's ToPropertyKey runs AFTER the receiver is
/// validated, but AFTER the key expression itself is evaluated — node/V8's
/// order. `null[prop()]` still calls `prop()` (so a throwing key expression
/// wins), while `null[{toString(){throw …}}]` reports the nullish receiver and
/// never runs the key's `toString` (test262 compound-assignment/S11.13.2_A7.*).
#[test]
fn computed_member_key_validates_receiver_between_key_and_conversion() {
    // the key expression is evaluated first, so its throw wins.
    src_eq(
        "var base = null;\n\
         var prop = function() { throw new Error('key expr'); };\n\
         try { base[prop()] <<= 1; return 'nothrow'; }\n\
         catch (e) { return e.message; }",
        Value::String("key expr".into()),
    );
    // the receiver is validated before ToPropertyKey, so `toString` never runs.
    src_eq(
        "var calls = 0;\n\
         var base = null;\n\
         var prop = { toString: function() { calls++; throw new Error('key conv'); } };\n\
         try { base[prop] <<= 1; return 'nothrow'; }\n\
         catch (e) { return (e instanceof TypeError) + ':' + calls; }",
        Value::String("true:0".into()),
    );
    // a valid receiver still runs the conversion (node: "1,2").
    src_eq(
        "var o = {}; var k = [1,2]; o[k] = 'v'; return Object.keys(o)[0];",
        Value::String("1,2".into()),
    );
    // undefined behaves the same as null, on a plain read too.
    src_eq(
        "var calls = 0;\n\
         var base = undefined;\n\
         var prop = { toString: function() { calls++; return 'x'; } };\n\
         try { return base[prop]; } catch (e) { return (e instanceof TypeError) + ':' + calls; }",
        Value::String("true:0".into()),
    );
}

/// A `with` body resets the statement-completion value (spec WithStatement
/// step 8: `Completion(UpdateEmpty(C, undefined))`). So a `break`/`continue`
/// inside the body carries the BODY's last expression value, and a body with
/// no value-producing statement completes as `undefined` — test262
/// with/cptn-abrupt-empty.js.
#[test]
fn with_body_resets_statement_completion_value() {
    // body has a value-producing statement before the break → that value.
    src_eq(
        "return eval('1; do { 2; with({}) { 3; break; } 4; } while (false);');",
        Value::Int(3),
    );
    // body has none → undefined (node), not the enclosing block's 6.
    src_eq(
        "return eval('5; do { 6; with({}) { break; } 7; } while (false);');",
        Value::Undefined,
    );
    // `continue` behaves the same way.
    src_eq(
        "return eval('8; do { 9; with({}) { 10; continue; } 11; } while (false)');",
        Value::Int(10),
    );
    src_eq(
        "return eval('12; do { 13; with({}) { continue; } 14; } while (false)');",
        Value::Undefined,
    );
    // A plain `with` with no abrupt completion still yields its last value.
    src_eq(
        "return eval('with({}) { 3; }');",
        Value::Int(3),
    );
}

/// A `static` member's `[[HomeObject]]` is the CLASS itself, so `super.m`
/// resolves against `GetProto(class)`; an instance member's is
/// `class.prototype`, so `super.m` resolves against
/// `GetProto(class.prototype)` (ES 8.3.3). test262
/// assignment/target-super-identifier-reference-null.js pins the static case
/// with a null superclass: the RHS still evaluates, then PutValue throws.
#[test]
fn super_home_object_distinguishes_static_from_instance() {
    // static: super reads the STATIC superclass member.
    src_eq(
        "class E { static s() { return 'E.s'; } static get g() { return 'E.g'; } } \
         class F extends E { static s() { return 'F.s<-' + super.s(); } \
                              static get g() { return 'F.g<-' + super.g; } } \
         return F.s() + '|' + F.g;",
        Value::String("F.s<-E.s|F.g<-E.g".into()),
    );
    // instance: super reads the INSTANCE superclass member.
    src_eq(
        "class A { m() { return 'A.m'; } get x() { return 'A.x'; } } \
         class B extends A { m() { return 'B.m<-' + super.m(); } \
                              get x() { return 'B.x<-' + super.x; } } \
         return new B().m() + '|' + new B().x;",
        Value::String("B.m<-A.m|B.x<-A.x".into()),
    );
    // static super STORE through a null superclass: the RHS runs first, then
    // PutValue throws TypeError (node: count === 1).
    src_eq(
        "var count = 0; \
         class C { static m() { super.x = count += 1; } } \
         Object.setPrototypeOf(C, null); \
         try { C.m(); return 'no throw'; } catch (e) { return (e instanceof TypeError) + ':' + count; }",
        Value::String("true:1".into()),
    );
    // static super CALL with spread arguments.
    src_eq(
        "class E2 { static s(a, b) { return a + b; } } \
         class F2 extends E2 { static s(...a) { return super.s(...a); } } \
         return F2.s(1, 2);",
        Value::Int(3),
    );
}

/// A nested function DECLARATION must be visible to a closure created in the
/// same body. `enter_captured_env` seeds a placeholder (`undefined`, because a
/// function declaration is var-like) into the heap env for every name a nested
/// closure mentions; `lower_fn_decl_stmt` bound the closure to a REGISTER but
/// never published it into that slot, so the closure read the stale
/// placeholder and calling it failed with "Undefined is not a function".
/// Direct calls in the same body kept working (they read the register), which
/// is why the bug only surfaced through a closure — and it broke every test262
/// TDZ file, whose `assert.throws(ReferenceError, …)` wrapper is exactly such
/// a closure.
#[test]
fn nested_function_declaration_is_visible_to_closures() {
    // closure created after the declaration, called directly
    src_eq(
        "function outer() { function f() { return 1; } \
         var c = function() { return f(); }; return c() + f(); } \
         return outer();",
        Value::Int(2),
    );
    // closure created BEFORE the declaration (hoisting)
    src_eq(
        "function outer2() { var d = function() { return f2(); }; \
         function f2() { return 4; } return d(); } \
         return outer2();",
        Value::Int(4),
    );
    // closure passed as an argument to another function
    src_eq(
        "function call(g) { return g(); } \
         function outer3() { function f3() { return 7; } \
         return call(function() { return f3(); }); } \
         return outer3();",
        Value::Int(7),
    );
    // IIFE + arrow body, and a TDZ read through such a closure still throws
    src_eq(
        "var r; \
         (function() { function f4() { return x; } \
         try { f4(); r = 'no throw'; } catch (e) { r = e.name; } \
         let x; })(); \
         return r;",
        Value::String("ReferenceError".into()),
    );
}

/// Two sibling blocks may declare the same `let` name. `leave_lexical_scope`
/// only restored what the scope had SHADOWED, so a binding created inside the
/// block left a stale `lexical` entry behind with no register — the next
/// sibling block then tripped `enter_lexical_scope`'s invariant assertion and
/// the whole compile panicked (`{ let a = 1; } { let a = 2; }`).
#[test]
fn sibling_blocks_may_declare_the_same_let_name() {
    src_eq(
        "var r = ''; \
         { let a = 1; r += a; } \
         { let a = 2; r += a; } \
         return r;",
        Value::String("12".into()),
    );
    // the outer binding is untouched by the inner one
    src_eq(
        "var r = ''; \
         let a = 'out'; \
         { let a = 'in'; r += a; } \
         r += a; \
         return r;",
        Value::String("inout".into()),
    );
    // a `const` sibling, and a class sibling
    src_eq(
        "var r = ''; \
         { const c = 1; r += c; } \
         { const c = 2; r += c; } \
         return r;",
        Value::String("12".into()),
    );
}

/// A block-scoped `let`/`const` read or written through a closure created in
/// the same block must throw node's exact ReferenceError. The block now gets
/// its own environment object (seeded with the TDZ sentinel) that the closure
/// captures, so the binding is reachable — and uninitialized — instead of the
/// closure silently reading `undefined` from the global env.
#[test]
fn block_scoped_binding_tdz_is_visible_through_a_closure() {
    // read
    src_eq(
        "var r; \
         { function f() { return x + 1; } \
         try { f(); r = 'no throw'; } catch (e) { r = e.name + ': ' + e.message; } \
         let x; } \
         return r;",
        Value::String(
            "ReferenceError: Cannot access 'x' before initialization".into()
        ),
    );
    // write
    src_eq(
        "var r; \
         { function g() { x = 1; } \
         try { g(); r = 'no throw'; } catch (e) { r = e.name + ': ' + e.message; } \
         let x; } \
         return r;",
        Value::String(
            "ReferenceError: Cannot access 'x' before initialization".into()
        ),
    );
    // const
    src_eq(
        "var r; \
         { function h() { return x + 1; } \
         try { h(); r = 'no throw'; } catch (e) { r = e.name + ': ' + e.message; } \
         const x = 1; } \
         return r;",
        Value::String(
            "ReferenceError: Cannot access 'x' before initialization".into()
        ),
    );
    // AFTER the declaration the same closure sees the value
    src_eq(
        "var r; \
         { function f() { return x + 1; } \
         let x = 41; \
         r = f(); } \
         return r;",
        Value::Int(42),
    );
    // a block-level function DECLARATION is reachable through a closure too
    // (it is var-like: `undefined`, never the TDZ sentinel)
    src_eq(
        "var r; \
         { function f() { return 7; } \
         r = (function() { return f(); })(); } \
         return r;",
        Value::Int(7),
    );
}

#[test]
fn undeclared_read_is_an_unresolvable_reference() {
    // A sloppy script's plain READ of a name that is only ever ASSIGNED
    // (never declared) is an unresolvable reference: node throws
    // `ReferenceError: x is not defined`, it does NOT answer `undefined`.
    // The assignment creates the global property at RUNTIME, so a read that
    // executes before it still throws — and a read after it finds the value.
    let r = crate::vm::source::run_source("return x;");
    assert!(r.is_err(), "undeclared read must throw: {r:?}");
    let e = r.unwrap_err();
    assert!(e.contains("ReferenceError"), "expected ReferenceError, got: {e}");
    assert!(e.contains("x is not defined"), "message must name the binding: {e}");
    // operand order matters: the left operand is read before the assignment
    let r = crate::vm::source::run_source("return x + (x = 1);");
    assert!(r.is_err(), "read-then-assign must throw: {r:?}");
    // assign-then-read finds the property the write created
    src_eq("x = 6; return x;", Value::Int(6));
    // `typeof` never throws for an unresolvable reference — including one
    // that is only ever assigned elsewhere in the script.
    src_eq("return typeof zz_undeclared;", Value::String("undefined".into()));
    src_eq("q = 1; return typeof q;", Value::String("number".into()));
    // A name declared only inside a nested function and read at top level is
    // also an unresolvable reference at runtime (node throws too).
    let r = crate::vm::source::run_source(
        "function outer() { let q = 1; return q; } \
         outer(); return q;",
    );
    assert!(r.is_err(), "invisible binding read must throw: {r:?}");
    assert!(
        r.unwrap_err().contains("q is not defined"),
        "runtime ReferenceError expected"
    );
}

#[test]
fn nested_top_level_var_is_hoisted_to_the_global() {
    // `var` is function-scoped, so a `var` nested anywhere in the top-level
    // statement nest (a labeled loop, an `if`, a `try`) still binds a GLOBAL
    // — hoisted to the top of the script. A read before its initializer runs
    // therefore answers `undefined`, NOT `ReferenceError: x is not defined`.
    // The global pre-scan only inspects DIRECT top-level statements, so this
    // needed a recursive pass.
    src_eq(
        "do_out: while (1 === 1) { if (nested_v) break; \
         var nested_v = 5; break; } \
         return nested_v;",
        Value::Int(5),
    );
    src_eq(
        "if (true) { var in_if = 3; } return in_if;",
        Value::Int(3),
    );
    src_eq(
        "try { var in_try = 4; } catch (e) {} return in_try;",
        Value::Int(4),
    );
    // a `var` in a for-of head is a global too
    src_eq("for (var hv of [9]) {} return hv;", Value::Int(9));
    // but a `let` in a for-of head is BLOCK-scoped: `typeof` after the loop
    // is "undefined", not a TDZ throw
    src_eq(
        "var v; for (let [lx] of [[34]]) { v = lx; } return typeof lx;",
        Value::String("undefined".into()),
    );
    src_eq(
        "var v; for (let [lx] of [[34]]) { v = lx; } return v;",
        Value::Int(34),
    );
}

#[test]
fn primitive_wrapper_object_undergoes_to_primitive_in_addition() {
    // ES `+` runs ToPrimitive(hint "default") on BOTH operands before
    // choosing string-concat vs numeric addition. A `new String("a")`
    // wrapper has no observable valueOf/toString in the VM, so unwrapping
    // its [[PrimitiveValue]] IS its ToPrimitive result — exact, not a guess.
    // Without it `new String("a") + 1` fell through to numeric addition and
    // answered NaN instead of "a1" (node: "a1").
    src_eq(
        "return new String('a') + new String('b');",
        Value::String("ab".into()),
    );
    src_eq("return new String('a') + 1;", Value::String("a1".into()));
    src_eq("return 1 + new String('a');", Value::String("1a".into()));
    src_eq("return new String('a') + '';", Value::String("a".into()));
    // a Number wrapper still adds numerically
    src_eq("return new Number(7) + 1;", Value::Float(8.0));
    src_eq("return new Number(7.5) + 1;", Value::Float(8.5));
    src_eq("return new Boolean(false) + 1;", Value::Float(1.0));
}

mod numeric_keys {
    use super::super::run_source;
    use crate::reference::interpreter::Value;

    fn eq(src: &str, expect: Value) {
        assert_eq!(run_source(src), Ok(expect), "source: {src}");
    }
    fn err(src: &str, frag: &str) {
        match run_source(src) {
            Err(e) => assert!(e.contains(frag), "expected {frag:?} in {e:?} for {src}"),
            other => panic!("expected Err({frag:?}), got {other:?} for {src}"),
        }
    }

    #[test]
    fn ordinary_object_numeric_key_is_the_string_key() {
        // node: "one","two","one","one","one","one","one"
        eq("var o = { 1: 'one', 2: 'two' }; o[1]", Value::String("one".into()));
        eq("var o = { 1: 'one', 2: 'two' }; o[2]", Value::String("two".into()));
        eq("var o = { 1: 'one' }; o['1']", Value::String("one".into()));
        eq("var o = { 1: 'one' }; var k = 1; o[k]", Value::String("one".into()));
        eq("var o = { 1: 'one' }; var k = '1'; o[k]", Value::String("one".into()));
        eq("var o = { 1: 'one' }; o[1.0]", Value::String("one".into()));
        eq("var o = { 1: 'one' }; o[1 + 0]", Value::String("one".into()));
        // non-canonical strings are ordinary properties
        eq("var o = { 1: 'one' }; o['01']", Value::Undefined);
        eq("var o = { 1: 'one' }; o[-1]", Value::Undefined);
        eq("var o = { 1: 'one' }; o[' 1']", Value::Undefined);
        // writes, delete, in, descriptor
        eq("var o = {}; o[1] = 'x'; o[1]", Value::String("x".into()));
        eq("var o = {}; o[1] = 'x'; o['1']", Value::String("x".into()));
        eq("var o = { 1: 'one' }; delete o[1]; o[1]", Value::Undefined);
        eq("var o = { 1: 'one' }; delete o['1']; o[1]", Value::Undefined);
        eq("var o = { 1: 'one' }; delete o[1]; '1' in o", Value::Bool(false));
        eq("var o = { 1: 'one' }; delete o[2]", Value::Bool(true));
        // array element delete leaves a hole and keeps length (node: 3, false)
        eq("var a = [10,20,30]; delete a[1]; a.length", Value::Int(3));
        eq("var a = [10,20,30]; delete a['1']; '1' in a", Value::Bool(false));
        eq("var a = [10,20,30]; delete a[1]; a[1]", Value::Undefined);
        eq("var a = [10,20,30]; delete a[1]; a[2]", Value::Int(30));
        eq("var o = { 1: 'one' }; 1 in o", Value::Bool(true));
        eq("var o = { 1: 'one' }; '1' in o", Value::Bool(true));
        eq("var o = { 1: 'one' }; '01' in o", Value::Bool(false));
        eq(
            "var o = { 1: 'one' }; Object.getOwnPropertyDescriptor(o, 1).value",
            Value::String("one".into()),
        );
        eq(
            "var o = { 1: 'one' }; Object.getOwnPropertyDescriptor(o, '1').value",
            Value::String("one".into()),
        );
        eq("var o = { 1: 'one', a: 2 }; Object.keys(o).join(',')", Value::String("1,a".into()));
        eq("var o = { 1: 'one' }; var r = {...o}; Object.keys(r).join(',')", Value::String("1".into()));
        eq("var o = { 1: 'one' }; var r = {...o}; r[1]", Value::String("one".into()));
        eq("var o = { 1: 'one' }; JSON.stringify(o)", Value::String("{\"1\":\"one\"}".into()));
    }

    #[test]
    fn array_string_index_reads_the_backing_store() {
        // node: 20, 20, undefined
        eq("var a = [10,20,30]; a['1']", Value::Int(20));
        eq("var a = [10,20,30]; var k = '1'; a[k]", Value::Int(20));
        eq("var a = [10,20,30]; a['01']", Value::Undefined);
        eq("var a = [10,20,30]; a.length", Value::Int(3));
        eq("var a = [10,20,30]; '1' in a", Value::Bool(true));
        eq("var a = [10,20,30]; '01' in a", Value::Bool(false));
        // spread of an array copies its indices as string keys
        eq("var a = [1,2,3]; var r = {...a}; Object.keys(r).join(',')", Value::String("0,1,2".into()));
        eq("var a = [1,2,3]; var r = {...a}; r[1]", Value::Int(2));
    }

    #[test]
    fn object_rest_excludes_computed_keys() {
        // node: "1|2|3|||{\"bar\":2,\"baz\":3}"
        eq(
            "var a = 'foo'; var b, rest; var vals = { foo: 1, bar: 2, baz: 3 }; \
             var result = ({[a]: b, ...rest} = vals); \
             [b, rest.bar, rest.baz, rest.foo, Object.getOwnPropertyDescriptor(rest, 'foo'), \
             JSON.stringify(rest)].join('|')",
            Value::String("1|2|3|||{\"bar\":2,\"baz\":3}".into()),
        );
        // numeric computed key: ToPropertyKey(1) === "1", so "1" is excluded
        // node: "one||two|three"
        eq(
            "var k = 1; var x, rest; var vals = { 1: 'one', 2: 'two', 3: 'three' }; \
             ({[k]: x, ...rest} = vals); [x, rest[1], rest[2], rest[3]].join('|')",
            Value::String("one||two|three".into()),
        );
        // float 1.0 canonicalizes to "1" too — node: "one||two"
        eq(
            "var k = 1.0; var x, rest; var vals = { 1: 'one', 2: 'two' }; \
             ({[k]: x, ...rest} = vals); [x, rest[1], rest[2]].join('|')",
            Value::String("one||two".into()),
        );
        // string "1" — node: "one||two"
        eq(
            "var k = '1'; var x, rest; var vals = { 1: 'one', 2: 'two' }; \
             ({[k]: x, ...rest} = vals); [x, rest[1], rest[2]].join('|')",
            Value::String("one||two".into()),
        );
        // array key → ToPropertyKey([1]) === "1" — node: "one||two"
        eq(
            "var k = [1]; var x, rest; var vals = { 1: 'one', 2: 'two' }; \
             ({[k]: x, ...rest} = vals); [x, rest[1], rest[2]].join('|')",
            Value::String("one||two".into()),
        );
        // object key → "[object Object]" — node: "oo||1"
        eq(
            "var k = {}; var x, rest; var vals = { '[object Object]': 'oo', z: 1 }; \
             ({[k]: x, ...rest} = vals); [x, rest['[object Object]'], rest.z].join('|')",
            Value::String("oo||1".into()),
        );
        // symbol key: the rest keeps the string-keyed entries
        // (`[undefined, 1, 2].join('|')` → "|1|2" in node)
        eq(
            "var s = Symbol('s'); var x, rest; var vals = { a: 1, b: 2 }; \
             ({[s]: x, ...rest} = vals); [x, rest.a, rest.b].join('|')",
            Value::String("|1|2".into()),
        );
        // declaration form (Pattern::Object) — node: "one||two"
        eq(
            "var k = 1; var {[k]: x, ...rest} = { 1: 'one', 2: 'two' }; \
             [x, rest[1], rest[2]].join('|')",
            Value::String("one||two".into()),
        );
        // for-of head form — node: "1|2|"
        eq(
            "var a = 'foo'; var b, rest; var vals = { foo: 1, bar: 2 }; \
             for ({[a]: b, ...rest} of [vals]) {} [b, rest.bar, rest.foo].join('|')",
            Value::String("1|2|".into()),
        );
        // a rest element before a computed key is a SyntaxError (node too)
        err(
            "var a = 'foo'; var b, rest; var vals = { foo: 1, bar: 2 }; \
             ({...rest, [a]: b} = vals); 1",
            "rest element must be the last element",
        );
    }


    #[test]
    fn to_prop_key_runs_builtin_to_string() {
        // ToPropertyKey on an array/object calls its toString (a BuiltinMethod
        // in the VM) — node: "1,2" and "[object Object]"
        eq("var k = [1,2]; var o = {}; o[k] = 'v'; Object.keys(o)[0]", Value::String("1,2".into()));
        eq("var k = {}; var o = {}; o[k] = 'v'; Object.keys(o)[0]", Value::String("[object Object]".into()));
        // valueOf returning a primitive wins over toString ONLY when
        // toString does not answer first: ToPropertyKey uses a STRING hint,
        // so ToPrimitive tries `toString` before `valueOf`. An object with
        // only `valueOf` inherits Object.prototype.toString → "[object
        // Object]" (a primitive), so valueOf never runs (node agrees). To
        // make valueOf win, toString must return a non-primitive.
        eq(
            "var o = { valueOf: function () { return 7; } }; var t = {}; t[o] = 'v'; \
             Object.keys(t)[0]",
            Value::String("[object Object]".into()),
        );
        eq(
            "var o = { valueOf: function () { return 7; }, toString: function () { return {}; } }; \
             var t = {}; t[o] = 'v'; Object.keys(t)[0]",
            Value::String("7".into()),
        );
        // both non-primitive → TypeError (node)
        err(
            "var o = { valueOf: function () { return {}; }, toString: function () { return {}; } }; \
             var t = {}; t[o] = 'v'; 1",
            "Cannot convert object to primitive value",
        );
    }

    #[test]
    fn computed_member_write_runs_the_setter() {
        // `o[k] = v` must run the SAME [[Set]] accessor dispatch as `o.k = v`
        // (ES §10.1.9 / §6.1.9.1): a `«set»<k>` slot on the receiver or its
        // prototype chain invokes the setter. node: "set string".
        eq(
            "var hit; var o = { set x(p) { hit = p; } }; o['x'] = 'set string'; hit",
            Value::String("set string".into()),
        );
        // A numeric-literal accessor key is stored under Number::toString
        // ("1e-7"), so a canonical-spelling lookup hits the same slot.
        eq(
            "var hit; class C { get 0.0000001() { return 'g'; } \
             set 0.0000001(p) { hit = p; } }; C.prototype['1e-7'] = 'set string'; hit",
            Value::String("set string".into()),
        );
        // Reading the accessor (no write) must NOT invoke the setter.
        eq(
            "var hit; class C { get 0.0000001() { return 'get string'; } \
             set 0.0000001(p) { hit = p; } }; C.prototype['1e-7']; String(hit)",
            Value::String("undefined".into()),
        );
        // A getter-only accessor silently ignores the write in sloppy mode.
        eq(
            "var o = { get x() { return 'g'; } }; o['x'] = 'v'; o['x']",
            Value::String("g".into()),
        );
    }

    #[test]
    fn field_initializer_named_evaluation() {
        // NamedEvaluation: an anonymous function/arrow assigned to a class
        // field takes the field's name. A PRIVATE field keeps its `#`
        // (node: `class C { static #f = () => {} } C.f.name === "#f"`), and a
        // public field drops nothing (`static field = function(){}` →
        // "field").
        eq(
            "class C {\n\
             \x20 static #field = () => 'Test262';\n\
             \x20 static access() { return this.#field; }\n\
             }\n\
             C.access().name",
            Value::String("#field".into()),
        );
        eq(
            "class C {\n\
             \x20 static field = function () { return 42; };\n\
             }\n\
             C.field.name",
            Value::String("field".into()),
        );
        // An instance private field initializer arrow gets `#m` too.
        eq(
            "class C {\n\
             \x20 #m = () => 'x';\n\
             \x20 get() { return this.#m; }\n\
             }\n\
             (new C()).get().name",
            Value::String("#m".into()),
        );
    }

    /// ES OrdinarySetWithOwnDescriptor: the [[Set]] walk stops at the FIRST
    /// own descriptor, data or accessor. An own writable DATA field on the
    /// receiver absorbs the write even when an accessor with the same name
    /// sits further up the chain.
    #[test]
    fn own_data_field_wins_over_an_inherited_accessor() {
        // node: `fun.prototype.constructor = x` writes fun.prototype's own
        // `constructor` field even after Object.prototype's `constructor`
        // became an accessor.
        eq(
            "var g = function () { return 100; };\n\
             var s = function (v) {};\n\
             Object.defineProperty(Object.prototype, 'constructor', { get: g, set: s, configurable: true });\n\
             var fun = function () {};\n\
             fun.prototype.constructor = 'UV';\n\
             Object.getOwnPropertyDescriptor(fun.prototype, 'constructor').value",
            Value::String("UV".into()),
        );
        // A plain object's own writable field likewise wins over the
        // inherited accessor.
        eq(
            "var g = function () { return 100; };\n\
             var s = function (v) {};\n\
             Object.defineProperty(Object.prototype, 'constructor', { get: g, set: s, configurable: true });\n\
             var o = { constructor: 1 };\n\
             o.constructor = 'UV';\n\
             o.constructor",
            Value::String("UV".into()),
        );
    }

    /// ES ValidateAndApplyPropertyDescriptor step 6: converting an existing
    /// own DATA property into an accessor removes [[Value]]/[[Writable]].
    #[test]
    fn define_property_accessor_replaces_the_data_field() {
        eq(
            "var o = { x: 1 };\n\
             Object.defineProperty(o, 'x', { get: function () { return 42; }, configurable: true });\n\
             o.x",
            Value::Int(42),
        );
        // The stale data field is gone, so the own-name list has one entry.
        eq(
            "var o = { x: 1 };\n\
             Object.defineProperty(o, 'x', { get: function () { return 42; }, configurable: true });\n\
             Object.getOwnPropertyNames(o).length",
            Value::Int(1),
        );
    }
}

#[cfg(test)]
mod zzprobe2 {
    use super::super::run_source;
    #[test]
    fn file_probe2() {
        let path = match std::env::var("JX_PROBE_FILE") { Ok(p) => p, Err(_) => return };
        let txt = std::fs::read_to_string(&path).expect("probe file");
        let mut out = String::new();
        for line in txt.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') { continue; }
            let (name, src) = match line.split_once("|||") { Some((a, b)) => (a.trim(), b), None => continue };
            let r = run_source(src);
            match r {
                Ok(v) => out.push_str(&format!("PROBE {name} => Ok({v:?})\n")),
                Err(e) => out.push_str(&format!("PROBE {name} => Err({e})\n")),
            }
        }
        if let Ok(op) = std::env::var("JX_PROBE_OUT") { std::fs::write(op, out).expect("out"); }
    }

    // AST dump probe: JX_PROBE_AST points at a probe file (same format as
    // file_probe2); each source is parsed and its statement list dumped.
    #[test]
    fn ast_probe() {
        let path = match std::env::var("JX_PROBE_AST") { Ok(p) => p, Err(_) => return };
        let txt = std::fs::read_to_string(&path).expect("probe file");
        let mut out = String::new();
        for line in txt.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') { continue; }
            let (name, src) = match line.split_once("|||") { Some((a, b)) => (a.trim(), b), None => continue };
            match crate::frontend::parse(src) {
                Ok(p) => out.push_str(&format!("AST {name} => {:#?}\n", p.body)),
                Err(e) => out.push_str(&format!("AST {name} => PARSEERR {e}\n")),
            }
        }
        if let Ok(op) = std::env::var("JX_PROBE_OUT") { std::fs::write(op, out).expect("out"); }
    }

    // Whole-file VM probe: JX_PROBE_WHOLE points at a file listing .js paths
    // (one per line); each is run through the VM's core path (parse → lower →
    // run) and the VM's own result is appended to JX_PROBE_OUT. This is the
    // only way to see what the VM *actually* computed, because the binary
    // routes the same source through the reference interpreter first.
    #[test]
    fn whole_file_probe() {
        let listpath = match std::env::var("JX_PROBE_WHOLE") { Ok(p) => p, Err(_) => return };
        let list = std::fs::read_to_string(&listpath).expect("whole probe list");
        use std::io::Write;
        let mut sink: Option<std::fs::File> = std::env::var("JX_PROBE_OUT").ok().map(|op| {
            std::fs::OpenOptions::new().create(true).append(true).open(op).expect("out")
        });
        for path in list.lines() {
            let path = path.trim();
            if path.is_empty() { continue; }
            let line = match std::fs::read_to_string(path) {
                Err(e) => format!("WHOLE {path} => READERR {e}\n"),
                Ok(src) => match run_source(&src) {
                    Ok(v) => format!("WHOLE {path} => Ok({v:?})\n"),
                    Err(e) => format!("WHOLE {path} => Err({e})\n"),
                },
            };
            if let Some(f) = sink.as_mut() { f.write_all(line.as_bytes()).expect("write"); f.flush().ok(); }
            else { print!("{line}"); }
        }
    }
}

/// Binding-name positions and rest-pattern parameters.
///
/// Two lowering defects are pinned here:
///
/// 1. **Escaped-keyword binding names.** The front end's escape pre-pass
///    pushes one `ESC_SENTINEL` per escape run that spells a keyword, and
///    `fix_ident` strips only ONE leading sentinel — so an identifier with two
///    such runs (`\u0061s\u0079nc` → `\uFDD1\uFDD1async`) leaked one into the
///    binding name, and the binding was spelled with the sentinel. Every
///    binding-name position (declarator name, object-pattern shorthand,
///    object-pattern key) must strip all of them.
///
/// 2. **Rest parameters whose element is a pattern.** `function f(...[a]) {}`
///    reaches the lowering as the marker `"...[a]"` (the parser keeps only
///    `Pattern::to_marker_text()` and drops the AST), so the pattern's names
///    were never declared and every read was a ReferenceError. The lowering
///    now reconstructs the pattern and destructures the collected rest array.
#[cfg(test)]
mod binding_names_and_rest_patterns {
    use super::super::run_source;
    use crate::reference::interpreter::Value;

    fn eq(src: &str, expect: Value) {
        assert_eq!(run_source(src), Ok(expect), "source: {src}");
    }

    // ---- escaped-keyword binding names -------------------------------------

    /// `\u0061s\u0079nc` is two escape runs that both spell keyword pieces
    /// (`a`+`sync` → `async`), so the pre-pass pushes two sentinels and
    /// `fix_ident` removes only one. Every binding position must strip both.
    #[test]
    fn two_escape_runs_do_not_leak_a_sentinel_into_a_binding_name() {
        // Declarator name.
        eq("var \\u0061s\\u0079nc = 11; typeof async", Value::String("number".into()));
        // Object-pattern shorthand: the parser copies the raw key text into
        // the binding name AND uses it as the property key.
        eq(
            "var o = { \\u0061s\\u0079nc: 7 }; var { \\u0061s\\u0079nc } = o; typeof async",
            Value::String("number".into()),
        );
        // The property key itself must be spelled without the sentinel too.
        eq(
            "var o = { \\u0061s\\u0079nc: 7 }; var { \\u0061s\\u0079nc } = o; async",
            Value::Int(7),
        );
        // `let` goes through the same declarator path.
        eq("let \\u0061s\\u0079nc = 5; typeof async", Value::String("number".into()));
        // A single escape run was already handled (`fix_ident` strips it); it
        // must keep working.
        eq("var \\u0061sync = 3; typeof async", Value::String("number".into()));
        // A name with no escape run is untouched.
        eq("var plain = 1; typeof plain", Value::String("number".into()));
    }

    // ---- rest parameters whose element is a pattern ------------------------

    /// The faithful subset: no default expression and no computed key, so the
    /// marker text renders the pattern injectively.
    #[test]
    fn rest_pattern_parameters_bind_their_names() {
        // Plain rest still works (the pre-existing path).
        eq("function f(...a) { return a.length; } f(1, 2)", Value::Int(2));
        // Array patterns.
        eq("function f(...[a]) { return a; } f(7)", Value::Int(7));
        eq("function f(...[a, b]) { return a + b; } f(7, 8)", Value::Int(15));
        eq("function f(...[a, ...r]) { return r.length; } f(1, 2, 3)", Value::Int(2));
        eq("function f(...[, b]) { return b; } f(7, 8)", Value::Int(8));
        eq("function f(...[[a]]) { return a; } f([9])", Value::Int(9));
        // A rest parameter is last, so it binds after an earlier default.
        eq("function f(x = 1, ...[a]) { return x + a; } f(undefined, 5)", Value::Int(6));
        // Arrow (expression body) and method forms route through different
        // lowering arms; both must destructure.
        eq("var g = (...[a]) => a; g(13)", Value::Int(13));
        eq("var g = (...[a, b]) => a + b; g(1, 2)", Value::Int(3));
        eq("var o = { m(...[a]) { return a; } }; o.m(14)", Value::Int(14));
        // Generators park at the prologue boundary; the rest pattern must
        // still be destructured before the first `yield` resumes.
        eq(
            "function* g(...[a]) { yield a; } g(15).next().value",
            Value::Int(15),
        );
        // The rest array is a real array, so an object pattern reads
        // properties off it (`{a}` of `[{...}]` is `undefined`) — matching
        // node.
    }

    /// Defaults, computed keys and object patterns inside a rest parameter.
    ///
    /// These used to be declined: the parser keeps only `Pattern::to_marker_text()`
    /// for a rest parameter, which drops a default expression, renders a
    /// computed key as debug text, and spells a shorthand `{a}` and a rename
    /// `{a: b}` identically — so reconstructing one from the marker text
    /// looked like guessing. The marker now carries enough to reconstruct
    /// them, and every answer below is node v22.24.0's for the same program:
    /// a rest parameter collects the arguments into an ARRAY, so an object
    /// pattern over it reads properties off that array (`{a}` is `undefined`)
    /// rather than destructuring the first argument.
    #[test]
    fn rest_pattern_defaults_computed_keys_and_object_patterns_bind_node_answers() {
        // A default expression in the element pattern.
        eq("function f(...[a = 5]) { return a; } f()", Value::Int(5));
        eq("function f(...[a = 5]) { return a; } f(undefined)", Value::Int(5));
        eq("function f(...[a = 5]) { return a; } f(1)", Value::Int(1));
        // A computed key: `{[k]: a}` reads `rest[k]`.
        eq(
            "var k = 'x'; function f(...{[k]: a}) { return a; } f({x: 1})",
            Value::Undefined,
        );
        // Object patterns read properties off the collected rest array.
        eq("function f(...{a}) { return a; } f({a: 3})", Value::Undefined);
        eq("function f(...{a: b}) { return b; } f({a: 4})", Value::Undefined);
        eq(
            "function f(...{a, ...rest}) { return a; } f({a: 1, b: 2})",
            Value::Undefined,
        );
        eq("function f(...[{a}]) { return a; } f([{a: 6}])", Value::Undefined);
        // The rest array itself is still the value being destructured.
        eq("function f(...{length}) { return length; } f(1, 2, 3)", Value::Int(3));
        // Nothing above is a panic: every one answers.
        for src in [
            "function f(...[a = 5]) { return a; } f()",
            "function f(...{a}) { return a; } f({a: 3})",
            "function f(...{a: b}) { return b; } f({a: 4})",
        ] {
            assert!(run_source(src).is_ok(), "must answer, not refuse: {src}");
        }
    }
}

// ---------------------------------------------------------------------------
// ToPropertyKey on an object (ES ToPrimitive, hint "string"). Every expected
// value below was cross-checked with node v22.23.5 on the equivalent program.
//
// The chain is `@@toPrimitive` (called with the hint name) → `toString` →
// `valueOf`, and each method is resolved with GetMethod (`Get` + `IsCallable`),
// so a GETTER's return value is the method candidate rather than the
// conversion result.
// ---------------------------------------------------------------------------
mod to_property_key_chain {
    use super::super::run_source;
    use crate::reference::interpreter::Value;

    fn eq(src: &str, expect: Value) {
        assert_eq!(run_source(src), Ok(expect), "source: {src}");
    }
    fn err(src: &str, frag: &str) {
        match run_source(src) {
            Err(e) => assert!(e.contains(frag), "expected {frag:?} in {e:?} for {src}"),
            other => panic!("expected Err({frag:?}), got {other:?} for {src}"),
        }
    }

    /// `@@toPrimitive` is tried FIRST and is the only method that receives the
    /// hint name, so it wins over an own `toString`.
    #[test]
    fn to_primitive_is_tried_first_and_receives_the_hint_name() {
        eq(
            "var o = { [Symbol.toPrimitive]: function (h) { return 'tp:' + h; } }; \
             var x = {}; x[o] = 1; return Object.keys(x)[0];",
            Value::String("tp:string".into()),
        );
    }

    /// GetMethod is `Get` + `IsCallable`, and `Get` fires an accessor: a getter
    /// returning a NON-callable is not a method, so the chain advances and a
    /// non-callable `toString` is a TypeError (node agrees).
    #[test]
    fn a_getter_returning_a_non_callable_is_not_the_method() {
        err(
            "var o = { get toString() { return 'g'; } }; var x = {}; x[o] = 1; \
             return Object.keys(x)[0];",
            "TypeError",
        );
        // A getter returning a callable IS the method, and its result is used.
        eq(
            "var o = { get [Symbol.toPrimitive]() { return function () { return 'gtp'; }; } }; \
             var x = {}; x[o] = 1; return Object.keys(x)[0];",
            Value::String("gtp".into()),
        );
    }

    /// OrdinaryToPrimitive uses `Get`, not `GetMethod`: an absent OR
    /// non-callable `toString` simply advances to `valueOf`.
    #[test]
    fn a_non_callable_to_string_advances_to_value_of() {
        eq(
            "var o = { toString: 1, valueOf: function () { return 'v'; } }; \
             var x = {}; x[o] = 1; return Object.keys(x)[0];",
            Value::String("v".into()),
        );
    }

    /// `@@toPrimitive` is the one method whose ABSENCE is not an error but
    /// whose non-callable value IS, and an OBJECT result from it is a
    /// TypeError rather than a fallthrough to OrdinaryToPrimitive.
    #[test]
    fn a_non_callable_or_object_returning_to_primitive_is_a_type_error() {
        err(
            "var o = { [Symbol.toPrimitive]: 1 }; var x = {}; x[o] = 1; \
             return Object.keys(x)[0];",
            "TypeError",
        );
        err(
            "var o = { [Symbol.toPrimitive]: function () { return {}; } }; \
             var x = {}; x[o] = 1; return Object.keys(x)[0];",
            "TypeError",
        );
    }

    /// OrdinaryToPrimitive accepts a result only when it is NOT an Object, so a
    /// primitive WRAPPER (`Object(1)`) advances the chain like a plain `{}`.
    #[test]
    fn a_primitive_wrapper_result_advances_the_chain() {
        eq(
            "var o = { toString: function () { return Object(1); }, \
                      valueOf: function () { return 'W'; } }; \
             var x = {}; x[o] = 1; return Object.keys(x)[0];",
            Value::String("W".into()),
        );
    }

    /// The chain state lives on the frame, so it must be reset at each
    /// ToPropertyKey: a previous key that finished on `toString` would
    /// otherwise silently skip `@@toPrimitive` for the next one.
    #[test]
    fn two_keys_in_one_frame_do_not_leak_chain_state() {
        eq(
            "var a = { toString: function () { return 'A'; } }; \
             var b = { [Symbol.toPrimitive]: function () { return 'B'; } }; \
             var x = {}; x[a] = 1; x[b] = 2; return Object.keys(x).join(',');",
            Value::String("A,B".into()),
        );
    }

    /// A BigInt is a heap object in this VM but a primitive in ES, so
    /// ToPrimitive must never run on it: its key is its decimal text.
    #[test]
    fn a_bigint_key_is_its_decimal_text() {
        eq(
            "var x = {}; x[10n] = 1; return Object.keys(x)[0];",
            Value::String("10".into()),
        );
    }

    /// A Proxy's [[Get]] trap is not dispatched by a plain property lookup, so
    /// the builtin-method table answers `Object.prototype.toString` for the
    /// "Proxy" shape. Without it `toString` resolves to `undefined` while
    /// `valueOf` still resolves, and ToPrimitive throws on the Proxy that
    /// `valueOf` returns (node keys "[object Object]").
    #[test]
    fn a_proxy_key_does_not_throw() {
        eq(
            "var x = {}; x[new Proxy({}, {})] = 1; return Object.keys(x)[0];",
            Value::String("[object Object]".into()),
        );
    }
}

/// ES ClassDefinitionEvaluation step 25 sets F.[[Prototype]] to the superclass
/// CONSTRUCTOR (not %Function.prototype%), so a derived class's statics
/// resolve through the superclass before %Function.prototype%. A builtin
/// superclass is a callable Value rather than a heap ObjectRef, so the class
/// object's proto link points at %Function.prototype% and the ordinary walk
/// would skip the superclass entirely: `class My extends Uint8Array {}` used
/// to lose `BYTES_PER_ELEMENT`, which made the test262
/// `resizableArrayBufferUtils` harness compute `10 * undefined` and build a
/// zero-length buffer.
mod builtin_superclass_statics {
    use super::super::run_source;
    use crate::reference::interpreter::Value;

    fn eq(src: &str, expect: Value) {
        assert_eq!(run_source(src), Ok(expect), "source: {src}");
    }

    /// The canonical regression: `BYTES_PER_ELEMENT` must reach the subclass.
    #[test]
    fn a_derived_class_inherits_the_superclass_static_data_property() {
        eq(
            "class My extends Uint8Array {} return My.BYTES_PER_ELEMENT;",
            Value::Int(1),
        );
    }

    /// Static METHODS resolve too, and through the superclass rather than
    /// %Function.prototype% (`from`/`of` are %TypedArray% statics).
    #[test]
    fn a_derived_class_inherits_the_superclass_static_methods() {
        eq(
            "class My extends Uint8Array {} return typeof My.from + ',' + typeof My.of;",
            Value::String("function,function".into()),
        );
    }

    /// A non-typed-array builtin superclass behaves the same way.
    #[test]
    fn a_derived_class_of_array_inherits_array_statics() {
        eq(
            "class My extends Array {} return typeof My.from + ',' + typeof My.of + ',' + My.isArray([]);",
            Value::String("function,function,true".into()),
        );
    }

    /// Falling through to the ordinary chain still works: the superclass has
    /// no `bind`, so %Function.prototype%.bind resolves (node agrees).
    #[test]
    fn a_key_the_superclass_lacks_still_resolves_on_function_prototype() {
        eq(
            "class My extends Uint8Array {} return typeof My.bind;",
            Value::String("function".into()),
        );
    }

    /// A class expression binding behaves identically to a declaration.
    #[test]
    fn a_class_expression_inherits_the_same_statics() {
        eq(
            "var My = class extends Uint8Array {}; return My.BYTES_PER_ELEMENT;",
            Value::Int(1),
        );
    }

    /// The subclass's OWN statics still shadow the inherited ones.
    #[test]
    fn an_own_static_shadows_the_inherited_one() {
        eq(
            "class My extends Uint8Array { static BYTES_PER_ELEMENT = 8; } return My.BYTES_PER_ELEMENT;",
            Value::Int(8),
        );
    }

    /// A heap-class superclass keeps using the ordinary prototype walk: the
    /// delegation must not fire for it.
    #[test]
    fn a_heap_superclass_is_unaffected() {
        eq(
            "class A { static s = 1; } class B extends A {} return B.s;",
            Value::Int(1),
        );
    }
}

/// `Object.setPrototypeOf` with a prototype that is not a heap object.
///
/// ES `Object.setPrototypeOf` step 2 only requires the prototype to be an
/// Object, and a builtin function IS an Object — so the call must succeed
/// where the VM used to refuse with "invalid Object.setPrototypeOf
/// arguments". `proto_of` encodes a prototype as a heap index and therefore
/// cannot represent a callable Value, so the retarget is recorded in a side
/// table (`Interpreter::proto_override`) that the property walk, the
/// prototype accessor and GetSuperConstructor all consult.
mod set_prototype_of_builtin {
    use super::super::run_source;
    use crate::reference::interpreter::Value;

    fn eq(src: &str, expect: Value) {
        assert_eq!(run_source(src), Ok(expect), "source: {src}");
    }

    /// The call itself must not throw.
    #[test]
    fn a_builtin_function_is_a_valid_prototype() {
        eq(
            "class C extends Object {} Object.setPrototypeOf(C, parseInt); return 'ok';",
            Value::String("ok".into()),
        );
    }

    /// The retarget is observable through the ordinary accessor.
    #[test]
    fn get_prototype_of_reports_the_retargeted_builtin() {
        eq(
            "class C extends Object {} Object.setPrototypeOf(C, parseInt); \
             return Object.getPrototypeOf(C) === parseInt;",
            Value::Bool(true),
        );
    }

    /// ES GetSuperConstructor reads the class object's CURRENT
    /// [[Prototype]], not the heritage expression's value: after the
    /// retarget `super()` sees `parseInt`, which is not a constructor, so it
    /// is a TypeError (node: "Super constructor parseInt of C is not a
    /// constructor"). This is the exact shape of
    /// `language/expressions/super/call-proto-not-ctor.js`.
    #[test]
    fn super_call_uses_the_retargeted_prototype() {
        eq(
            "var c; class C extends Object { constructor() { \
                 try { super(); } catch (e) { c = e.constructor; } } } \
             Object.setPrototypeOf(C, parseInt); \
             try { new C(); } catch (_) {} \
             return c === TypeError;",
            Value::Bool(true),
        );
    }

    /// Control: without the retarget the same class constructs normally, so
    /// the side table is what makes the difference and not a broken
    /// superclass path.
    #[test]
    fn without_the_retarget_the_same_class_constructs() {
        eq(
            "class C extends Object {} return typeof new C();",
            Value::String("object".into()),
        );
    }

    /// Inherited statics follow the NEW prototype: `isArray` lived on the
    /// old superclass and is no longer reachable (node agrees).
    #[test]
    fn an_inherited_static_is_no_longer_reachable() {
        eq(
            "class C extends Array {} Object.setPrototypeOf(C, parseInt); \
             return typeof C.isArray;",
            Value::String("undefined".into()),
        );
    }

    /// Own properties are unaffected: the walk checks them before the
    /// prototype hop.
    #[test]
    fn own_properties_survive_the_retarget() {
        eq(
            "class C extends Array { static foo = 42; } \
             Object.setPrototypeOf(C, parseInt); return C.foo;",
            Value::Int(42),
        );
    }

    /// A retarget to a REAL object must win over the «super» slot: the
    /// accessor reads the heap link, and the slot is rewritten to match, so
    /// a stale builtin superclass is never reported afterwards.
    #[test]
    fn a_retarget_to_a_real_object_wins() {
        eq(
            "class C extends Object {} Object.setPrototypeOf(C, {}); \
             return typeof Object.getPrototypeOf(C);",
            Value::String("object".into()),
        );
    }

    /// `null` is a legal prototype and the heap link is its only record.
    #[test]
    fn a_retarget_to_null_is_observable() {
        eq(
            "class C extends Object {} Object.setPrototypeOf(C, null); \
             return Object.getPrototypeOf(C) === null;",
            Value::Bool(true),
        );
    }

    /// ES GetSuperBase for a STATIC member is `GetProto(class object)`, so
    /// `super.m` there must resolve on the builtin superclass — the slot is
    /// what makes that possible when the heap link cannot name it.
    #[test]
    fn a_static_super_read_resolves_on_the_builtin_superclass() {
        eq(
            "class C extends Array { static m() { return typeof super.isArray; } } \
             return C.m();",
            Value::String("function".into()),
        );
    }

    /// Control for the previous test: the same read on a base class has no
    /// superclass to resolve against and answers `undefined`.
    #[test]
    fn a_static_super_read_on_a_base_class_is_undefined() {
        eq(
            "class C { static m() { return typeof super.isArray; } } return C.m();",
            Value::String("undefined".into()),
        );
    }
}

/// `%GeneratorFunction.prototype%` must really exist and own
/// `prototype`/`constructor`, with `%Function.prototype%` as its
/// [[Prototype]].
///
/// This is what makes `Object.getPrototypeOf(function*(){}).constructor`
/// the GeneratorFunction constructor, which test262's
/// `subclass/builtin-objects/GeneratorFunction/*` tests rely on: they
/// recover the constructor from a generator function object and subclass
/// it. When the intrinsic is missing the read answers `undefined` and the
/// class definition throws "Class extends value is not a constructor or
/// null".
mod generator_function_intrinsics {
    use super::super::run_source;
    use crate::reference::interpreter::Value;

    fn eq(src: &str, expect: Value) {
        assert_eq!(run_source(src), Ok(expect), "source: {src}");
    }

    /// The canonical regression: the recovered constructor is callable.
    #[test]
    fn a_generator_function_object_exposes_its_constructor() {
        eq(
            "var GF = Object.getPrototypeOf(function* () {}).constructor; \
             return typeof GF;",
            Value::String("function".into()),
        );
    }

    /// The intrinsic's own properties, in node's order.
    #[test]
    fn the_intrinsic_owns_prototype_and_constructor() {
        eq(
            "var p = Object.getPrototypeOf(function* () {}); \
             return Object.getOwnPropertyNames(p).join(',');",
            Value::String("prototype,constructor".into()),
        );
    }

    /// `%GeneratorFunction.prototype%.prototype` is `%Generator.prototype%`,
    /// so the two intrinsics stay cyclic.
    #[test]
    fn the_intrinsics_are_cyclic() {
        eq(
            "var g = function* () {}; \
             return Object.getPrototypeOf(g).prototype \
                  === Object.getPrototypeOf(g.prototype);",
            Value::Bool(true),
        );
    }

    /// `%GeneratorFunction.prototype%`'s [[Prototype]] is
    /// `%Function.prototype%`, so a generator function inherits
    /// `call`/`apply`/`bind`.
    #[test]
    fn a_generator_function_inherits_from_function_prototype() {
        eq(
            "return typeof Object.getPrototypeOf(function* () {}).call;",
            Value::String("function".into()),
        );
    }

    /// The exact shape of the two gate tests: recover the constructor and
    /// subclass it. `super()` runs the GeneratorFunction constructor, whose
    /// result IS a generator function object — so `typeof new Gfn()` is
    /// "function", not "object" (node agrees).
    #[test]
    fn a_class_can_extend_the_recovered_constructor() {
        eq(
            "var GF = Object.getPrototypeOf(function* () {}).constructor; \
             class Gfn extends GF {} return typeof new Gfn();",
            Value::String("function".into()),
        );
    }

    /// The subclassed instance is a real generator function: calling it
    /// returns an iterator that yields.
    #[test]
    fn a_subclassed_generator_function_produces_a_working_iterator() {
        eq(
            "var GF = Object.getPrototypeOf(function* () {}).constructor; \
             class Gfn extends GF {} \
             var gfn = new Gfn('a', 'yield a; yield a * 2;'); \
             var it = gfn(42); \
             return it.next().value + ',' + it.next().value;",
            Value::String("42,84".into()),
        );
    }

    /// `%Generator.prototype%.constructor` is `%GeneratorFunction.prototype%`
    /// (the prototype object — exactly what `Object.getPrototypeOf(g)` returns),
    /// NOT `%GeneratorFunction%` itself. Node: comparing it to
    /// `Object.getPrototypeOf(g)` is `true`; comparing it to that object's
    /// `.constructor` (`%GeneratorFunction%`) is `false`.
    #[test]
    fn the_generator_prototype_constructor_is_the_constructor() {
        eq(
            "var g = function* () {}; \
             return Object.getPrototypeOf(g.prototype).constructor \
                  === Object.getPrototypeOf(g);",
            Value::Bool(true),
        );
    }

    /// Control: the async-generator intrinsics were never lost, and the
    /// sync pair must not disturb them.
    #[test]
    fn the_async_generator_intrinsics_still_work() {
        eq(
            "var AGF = Object.getPrototypeOf(async function* () {}).constructor; \
             return typeof AGF + ',' + typeof AGF.prototype;",
            Value::String("function,object".into()),
        );
    }
}

/// `%SharedArrayBuffer%`'s `@@species` accessor and the observable
/// `ToIntegerOrInfinity` of `ArrayBuffer.prototype.slice`'s bounds.
///
/// Both were wrong in the same way: a step that needs the ordinary guest
/// machinery was answered with a refusal instead.
///
/// * `SharedArrayBuffer[Symbol.species]` — and therefore
///   `SharedArrayBuffer.prototype.slice`, which reads it through
///   `SpeciesConstructor` — threw `TypeError: unknown builtin method:
///   SharedArrayBuffer.get [Symbol.species]`, because `builtin_call`
///   dispatches the intrinsic species getters from an explicit tag list with
///   no arm for that spelling. The accessor only returns its `this` value, so
///   it publishes `%ArrayBuffer%`'s tag instead (node: `SAB[@@species] ===
///   SAB`, `class S extends SAB {}` ⇒ `S[@@species] === S`).
/// * `ArrayBuffer.prototype.slice(objStart, objEnd)` — ES 25.1.4.3 steps 4-6
///   are `ToIntegerOrInfinity(start)` then `(end)`, each of which may run
///   `valueOf`/`@@toPrimitive` guest code. The bound was refused with
///   `ArrayBuffer.slice index requires observable coercion`, which escaped the
///   VM as a host error instead of a JS value (node: `"start-end"` observed in
///   that order, and the converted bounds applied).
mod buffer_species_and_slice_bounds {
    use super::super::run_source;
    use crate::reference::interpreter::Value;

    fn eq(src: &str, expect: Value) {
        assert_eq!(run_source(src), Ok(expect), "source: {src}");
    }

    /// The canonical regression: reading `@@species` off the shared buffer
    /// constructor answers the constructor itself.
    #[test]
    fn shared_array_buffer_species_answers_the_constructor() {
        eq(
            "return SharedArrayBuffer[Symbol.species] === SharedArrayBuffer;",
            Value::Bool(true),
        );
    }

    /// The accessor is inherited, so a subclass dispatches it with
    /// `this = S` (node: `S[Symbol.species] === S`).
    #[test]
    fn a_shared_array_buffer_subclass_species_answers_the_subclass() {
        eq(
            "class S extends SharedArrayBuffer {} return S[Symbol.species] === S;",
            Value::Bool(true),
        );
    }

    /// `slice` runs `SpeciesConstructor`, so it reads `@@species`: this is the
    /// path that used to throw for a shared buffer.
    #[test]
    fn shared_array_buffer_slice_honours_species() {
        eq(
            "var s = new SharedArrayBuffer(8).slice(0, 4); \
             return s.byteLength + ',' + (s.constructor === SharedArrayBuffer);",
            Value::String("4,true".into()),
        );
    }

    /// A subclassed shared buffer slices to another instance of the subclass.
    #[test]
    fn a_shared_array_buffer_subclass_slices_to_its_own_kind() {
        eq(
            "class S extends SharedArrayBuffer {} \
             var s = new S(8).slice(0, 4); \
             return s.byteLength + ',' + (s instanceof S);",
            Value::String("4,true".into()),
        );
    }

    /// `ToIntegerOrInfinity(start)` is observed strictly before `(end)`, and
    /// the converted bounds are the ones applied.
    #[test]
    fn array_buffer_slice_converts_object_bounds_in_spec_order() {
        eq(
            "var log = ''; \
             var r = new ArrayBuffer(8).slice( \
                 { valueOf: function () { log += 'start-'; return 0; } }, \
                 { valueOf: function () { log += 'end'; return 4; } }); \
             return log + ':' + r.byteLength;",
            Value::String("start-end:4".into()),
        );
    }

    /// The shared variant takes the same path (`SharedArrayBuffer.slice`).
    #[test]
    fn shared_array_buffer_slice_converts_object_bounds_in_spec_order() {
        eq(
            "var log = ''; \
             var r = new SharedArrayBuffer(8).slice( \
                 { valueOf: function () { log += 'start-'; return 0; } }, \
                 { valueOf: function () { log += 'end'; return 8; } }); \
             return log + ':' + r.byteLength;",
            Value::String("start-end:8".into()),
        );
    }

    /// A converted bound is truncated and clamped like a primitive one: 1.9
    /// truncates to 1 and a NaN end becomes 0, so the copy is empty.
    #[test]
    fn converted_bounds_are_truncated_and_clamped() {
        eq(
            "var r = new ArrayBuffer(8).slice( \
                 { valueOf: function () { return 1.9; } }, \
                 { valueOf: function () { return NaN; } }); \
             return String(r.byteLength);",
            Value::String("0".into()),
        );
    }

    /// A native function's own `name`/`length` are non-writable virtual rows
    /// through EVERY route: a computed key reaches `vm_set_prop` through
    /// `vm_set_elem`, and it used to store a real own row that shadowed them.
    #[test]
    fn a_computed_key_cannot_overwrite_native_fn_metadata() {
        eq(
            "var f=ArrayBuffer.isView; var k='name'; f[k]='x'; f.length=9; \
             return f.name + '/' + f.length;",
            Value::String("isView/1".into()),
        );
    }

    /// ... and both rows stay configurable, so `delete` really removes them —
    /// the two probes test262's `verifyProperty` runs on every builtin. The
    /// read after the delete answers `Function.prototype`'s empty name, not
    /// the deleted value.
    #[test]
    fn native_fn_metadata_stays_configurable() {
        eq(
            "var f=ArrayBuffer.isView; var n=delete f.name; \
             return n + ',' + (f.name==='') + ',' + \
                 Object.prototype.hasOwnProperty.call(f,'name');",
            Value::String("true,true,false".into()),
        );
    }

    /// A BigInt bound never runs guest code, so it takes `slice_bound`'s
    /// direct path — and reports ToNumber's own TypeError, as node does.
    #[test]
    fn a_bigint_bound_reports_the_to_number_type_error() {
        eq(
            "try { new ArrayBuffer(8).slice(1n); } \
             catch (e) { return String(e); } \
             return 'no throw';",
            Value::String("TypeError: Cannot convert a BigInt value to a number".into()),
        );
    }

    /// Only the object bound needs guest code: a primitive neighbour keeps its
    /// existing conversion and the pair still composes.
    #[test]
    fn a_primitive_bound_next_to_an_object_bound_still_converts() {
        eq(
            "var r = new ArrayBuffer(8).slice('2', { valueOf: function () { return 6; } }); \
             return String(r.byteLength);",
            Value::String("4".into()),
        );
    }
}

