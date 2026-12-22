//! Tier-1 baseline native execution — evidence suite (BASELINE R3-R4).
//!
//! Every test runs the same program twice: once on the JX-VM alone and once
//! through Tier 1, and requires the two answers to be *identical*. A test
//! that only checks "it did not crash" is not evidence; a test that checks
//! the VM fallback produced the answer is not a Tier-1 success either, so
//! the suite also asserts that native code really executed (native call
//! counters, and a native-address -> bytecode-PC lookup).
//!
//! The module under test is the library's own `backend::baseline` — the
//! subsystem the `jx` driver dispatches to under `JX_BASELINE_NATIVE` — so
//! the suite exercises exactly the code that ships, including the VM's own
//! cached property-lane helpers it shares.

use std::rc::Rc;
use std::time::Instant;

use jx_ir::backend::baseline;
use jx_ir::backend::baseline::CompiledUnit;
use jx_ir::frontend::lexer::tokenize;
use jx_ir::frontend::parser::Parser;
use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
use jx_ir::runtime::value::{ObjectRef, Value};
use jx_ir::vm::bytecode::BytecodeModule;
use jx_ir::vm::interpreter::Interpreter;
use jx_ir::vm::verify::verify_module;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn module_of(src: &str) -> BytecodeModule {
    let toks = tokenize(src).expect("tokenize");
    let prog = Parser::new(toks, true).parse_program().expect("parse");
    let lowered = BytecodeLowerer::lower_program(&prog).expect("lower");
    lowered.module
}

/// Read a top-level `var` binding out of the global environment object.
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

/// The JX-VM alone.
fn vm_program(src: &str) -> (Value, Interpreter) {
    let m = module_of(src);
    let mut vm = Interpreter::new();
    let v = vm.run(&m).expect("VM run");
    (v, vm)
}

/// Tier 1, on a fresh interpreter.
fn tier1_program(src: &str) -> (Value, Interpreter, CompiledUnit) {
    let m = module_of(src);
    let mut unit = CompiledUnit::compile(&m).expect("Tier-1 compile");
    let mut vm = Interpreter::new();
    let v = unit.run_program(&mut vm).expect("Tier-1 run");
    (v, vm, unit)
}

fn show(v: &Value) -> String {
    match v {
        Value::Int(i) => i.to_string(),
        Value::Float(f) => format!("{f}"),
        Value::Number(f) => format!("{f}"),
        Value::Bool(b) => b.to_string(),
        Value::String(s) => s.to_string(),
        Value::Null => "null".into(),
        Value::Undefined => "undefined".into(),
        other => format!("{other:?}"),
    }
}

/// Render a value's *content*, independent of which runtime representation
/// each path happened to pick.
///
/// The same JS string is an inline `Value::String` in one run and a heap
/// object in the other (the two paths concatenate differently), so comparing
/// `Value`s directly reports a difference in *representation*, not in
/// meaning. A heap value is therefore read back through the VM's own property
/// accessors: a string compares by its code units, which is what a user
/// observes. Only the scalar and string-like shapes this suite's programs
/// produce are expected here.
fn content_of(interp: &mut Interpreter, v: &Value) -> String {
    match v {
        Value::String(s) => format!("str:{s}"),
        Value::Int(i) => format!("int:{i}"),
        Value::Float(f) => format!("float:{f}"),
        Value::Number(f) => format!("num:{f}"),
        Value::Bool(b) => format!("bool:{b}"),
        Value::Null => "null".into(),
        Value::Undefined => "undef".into(),
        Value::Object(_) => {
            let mut s = String::from("str:");
            match interp.vm_get_prop(v.clone(), Value::String("length".into())) {
                Ok(Value::Int(n)) if n >= 0 => {
                    for i in 0..n {
                        match interp.vm_get_prop(v.clone(), Value::Int(i)) {
                            Ok(ch) => s.push_str(&content_of(interp, &ch)),
                            Err(_) => s.push('?'),
                        }
                    }
                }
                _ => s.push_str("<non-string>"),
            }
            s
        }
        other => format!("{other:?}"),
    }
}

/// The runtime counters are process-global and cumulative, so a per-test
/// assertion must difference them around the run under test.
fn delta(before: &baseline::BaselineStats, after: &baseline::BaselineStats) -> baseline::BaselineStats {
    baseline::BaselineStats {
        functions_compiled: after.functions_compiled,
        functions_declined: after.functions_declined,
        code_bytes: after.code_bytes,
        compile_nanos: after.compile_nanos,
        helper_calls: after.helper_calls - before.helper_calls,
        vm_op_calls: after.vm_op_calls - before.vm_op_calls,
        native_calls: after.native_calls - before.native_calls,
        gc_polls: after.gc_polls - before.gc_polls,
        gc_collections: after.gc_collections - before.gc_collections,
        guard_misses: after.guard_misses - before.guard_misses,
        bailouts: after.bailouts - before.bailouts,
        ic_hits: after.ic_hits - before.ic_hits,
        native_lex_hits: after.native_lex_hits - before.native_lex_hits,
    }
}

/// The runtime counters are process-global and cumulative, so a per-test
/// assertion must difference them around the run under test — and two parity
/// tests running concurrently would pollute each other's window. Serialize
/// the parity helper (the whole suite is ~3s single-threaded) so the
/// evidence is deterministic whatever the runner's thread count.
static PARITY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Assert VM and Tier-1 agree on the `out` binding, and that native code ran.
/// Returns the unit and the *per-run* counter delta.
fn assert_parity(src: &str, label: &str) -> (CompiledUnit, baseline::BaselineStats) {
    let _serial = PARITY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_, vm) = vm_program(src);
    let mut probe = CompiledUnit::compile(&module_of(src)).expect("probe compile");
    let before = probe.stats();
    let (_, t1, unit) = tier1_program(src);
    let after = unit.stats();
    let a = read_global(&vm, "out");
    let b = read_global(&t1, "out");
    assert_eq!(
        a.as_ref().map(show),
        b.as_ref().map(show),
        "{label}: VM and Tier-1 disagree"
    );
    let stats = delta(&before, &after);
    assert!(
        stats.native_calls > 0 || stats.functions_compiled > 0,
        "{label}: no Tier-1 native execution happened"
    );
    (unit, stats)
}

// ---------------------------------------------------------------------------
// programs
// ---------------------------------------------------------------------------

const FIB_SRC: &str = r#"
function fib(n) {
  if (n < 2) { return n; }
  return fib(n - 1) + fib(n - 2);
}
var out = 0;
for (var i = 0; i < 3; i++) { out = fib(18); }
"#;

/// The same program at a deeper recursion: the entry prologue (and therefore
/// every operation that transfers to the VM) is identical, so the VM-op
/// count must be *identical* while the native-call count scales.
const FIB_DEEP_SRC: &str = r#"
function fib(n) {
  if (n < 2) { return n; }
  return fib(n - 1) + fib(n - 2);
}
var out = 0;
for (var i = 0; i < 3; i++) { out = fib(22); }
"#;

const LOOP_SRC: &str = r#"
var out = 0;
var acc = 0;
for (var i = 0; i < 20000; i++) {
  acc = acc + i;
  if (acc > 1000000) { acc = acc - 1000000; }
}
out = acc;
"#;

const CLOSURE_SRC: &str = r#"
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
"#;

const PACKET_SRC: &str = r#"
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
"#;

const GETTER_SRC: &str = r#"
var log = { get value() { return 42; } };
var out = 0;
for (var i = 0; i < 5; i++) { out = out + log.value; }
"#;

const CONCAT_SRC: &str = r#"
var s = "a";
var out = 0;
for (var i = 0; i < 4; i++) { s = s + "b"; }
out = s.length;
"#;

/// `i++` on an Int: the inlined ToNumeric/NumericStep scalar lanes.
const NUMERIC_INT_SRC: &str = r#"
var out = 0;
var i = 0;
for (var j = 0; j < 5; j++) { i++; }
out = i;
"#;

/// `x++` on a Float: the Float lane of the inlined step.
const NUMERIC_FLOAT_SRC: &str = r#"
var out = 0;
var x = 1.5;
x++;
x++;
out = x;
"#;

/// `i--`: the decrement lane.
const NUMERIC_DEC_SRC: &str = r#"
var out = 0;
var i = 5;
i--;
out = i;
"#;

/// An Int step past `i32::MAX`: `int_or_float` widens the result to Float.
const NUMERIC_OVERFLOW_SRC: &str = r#"
var out = 0;
var i = 2147483647;
i++;
out = i;
"#;

const NUMERIC_FLOAT_NOINC_SRC: &str = r#"
var out = 0;
var x = 1.5;
x = x;
out = x;
"#;

/// The same programs with the increment replaced by a self-assign: the
/// entry prologue's own VM operations (the realm bootstrap) are identical,
/// so a difference in the VM-op count is exactly the cost of the step.
const NUMERIC_INT_NOINC_SRC: &str = r#"
var out = 0;
var i = 0;
for (var j = 0; j < 5; j++) { i = i; }
out = i;
"#;

const NUMERIC_DEC_NOINC_SRC: &str = r#"
var out = 0;
var i = 5;
i = i;
out = i;
"#;

const NUMERIC_OVERFLOW_NOINC_SRC: &str = r#"
var out = 0;
var i = 2147483647;
i = i;
out = i;
"#;

/// ToNumeric of a string: the runtime fallback (ToPrimitive, then ToNumber).
const NUMERIC_STRING_SRC: &str = r#"
var out = 0;
var s = "5";
s++;
out = s;
"#;

/// ToNumeric of an object with `valueOf`: the reentrant runtime fallback,
/// with a guest callback in the middle of the step.
const NUMERIC_OBJECT_SRC: &str = r#"
var out = 0;
var calls = 0;
var o = { valueOf: function() { calls = calls + 1; return 7; } };
o++;
out = o + calls;
"#;

/// ToNumeric/NumericStep of a BigInt: kept as a BigInt, stepped as a BigInt.
const NUMERIC_BIGINT_SRC: &str = r#"
var out = 0;
var b = BigInt(10);
b++;
out = (b == BigInt(11));
"#;

/// Stores to the same name under two different global-environment shapes
/// (a `var` declaration transitions the shape): the per-shape store-lane
/// cache must not confuse them.
const STORE_TWO_SHAPES_SRC: &str = r#"
var out = 0;
var a = 1;
a = a + 1;
var b = 2;
a = a + 10;
b = b + 1;
out = a * 100 + b;
"#;

/// A setter on the receiver: the guarded store lane must decline and the VM
/// must run the real setter.
const STORE_SETTER_SRC: &str = r#"
var out = 0;
var o = {};
Object.defineProperty(o, "p", {
  set: function (v) { this.q = v; },
  get: function () { return this.q; }
});
o.p = 5;
out = o.p;
"#;

/// A non-writable own data property: the guarded store lane must decline
/// (the VM's silent-failure answer in sloppy mode), and the value must not
/// change.
const STORE_READONLY_SRC: &str = r#"
var out = 0;
var o = {};
Object.defineProperty(o, "p", { value: 1, writable: false });
o.p = 2;
out = o.p;
"#;

// ---------------------------------------------------------------------------
// Richards components (the R6 admission target)
// ---------------------------------------------------------------------------

/// A TaskControlBlock: the constructor's five own-field writes (every one a
/// shape transition on a fresh object) plus the three methods the scheduler
/// calls in its inner loop, each of which reads and writes `this.state`.
///
/// The traversal loop lives in a function, exactly as in Richards: the
/// shared runtime handler's register transfer is priced by the *caller's*
/// register count, and a top-level loop would measure that instead of the
/// component functions.
const TCB_SRC: &str = r#"
function TaskControlBlock(link, id, priority, queue, task) {
  this.link = link;
  this.id = id;
  this.priority = priority;
  this.queue = queue;
  this.task = task;
  if (queue == null) { this.state = 2; } else { this.state = 3; }
}
TaskControlBlock.prototype.setRunning = function () { this.state = 0; };
TaskControlBlock.prototype.markAsHeld = function () { this.state = this.state + 4; };
TaskControlBlock.prototype.isHeldOrSuspended = function () {
  return this.state != 0 && this.state != 1;
};
// The scheduler's block walk: the constructor's six own-field writes (every
// one a shape transition on a fresh object) plus the per-block field reads
// the scheduler's inner loop performs. Counted so the exit condition is
// scalar and the walk measures the lanes.
function runBlocks(head, count) {
  var out = 0;
  var b = head;
  for (var i = 0; i < count; i++) {
    out = out + b.id + b.priority + b.state;
    b = b.link;
  }
  return out;
}
var out = 0;
var head = null;
for (var i = 0; i < 200; i++) {
  head = new TaskControlBlock(head, i, i % 7, null, i);
}
for (var j = 0; j < 50; j++) {
  out = out + runBlocks(head, 200);
}
"#;

/// A Scheduler with the `schedule`/`sendPacket` pair: the scheduler's own
/// counters are ordinary own fields, `sendPacket` writes the packet's fields,
/// and `Packet.addTo` rewrites its own link. Every one of those is a
/// `GetPropConst`/`SetPropConst` the guarded lanes answer.
///
/// The components are called DIRECTLY (not as `s.sendPacket(p)`): a method
/// call lowers to `CallMethodConst`, which the emitter hands to the VM as one
/// operation, so the method body would run on the VM and never reach the
/// guarded lanes. The direct form is the same component logic with the
/// bodies in Tier 1 — which is what these lanes are for.
const SCHED_SRC: &str = r#"
function Packet(link, id, kind) {
  this.link = link;
  this.id = id;
  this.kind = kind;
  this.a1 = 0;
}
// The scheduler's queue walk: every field read is a `GetPropConst` the
// guarded lanes answer from the inline cache, and the link hop is the same
// lane on the next object. A counted loop keeps the exit condition scalar so
// the walk measures the lanes, not the shared handler's register transfer.
function walkQueue(head, count) {
  var n = 0;
  var p = head;
  for (var i = 0; i < count; i++) {
    n = n + p.id + p.kind + p.a1;
    p = p.link;
  }
  return n;
}
var out = 0;
var head = null;
for (var i = 0; i < 200; i++) {
  head = new Packet(head, i, i % 3);
}
for (var j = 0; j < 50; j++) {
  out = out + walkQueue(head, 200);
}
"#;

/// The same components in their faithful METHOD form (`s.sendPacket(p)`).
/// A method call lowers to `CallMethodConst`, which the emitter performs as
/// one VM operation — so the method bodies run on the JX-VM and the guarded
/// lanes never see them. This is the end-to-end A/B shape: the component
/// functions still compile and run with exact parity, and the Tier-1 frames
/// around them are native.
const SCHED_METHOD_SRC: &str = r#"
function Packet(link, id, kind) {
  this.link = link;
  this.id = id;
  this.kind = kind;
  this.a1 = 0;
}
Packet.prototype.addTo = function (queue) { this.link = queue; return this; };
function Scheduler() {
  this.queueCount = 0;
  this.holdCount = 0;
  this.list = null;
  this.currentId = 0;
}
Scheduler.prototype.sendPacket = function (packet) {
  this.queueCount = this.queueCount + 1;
  packet.link = null;
  packet.id = this.currentId;
  return this.queueCount;
};
Scheduler.prototype.schedule = function (packet) {
  var n = 0;
  while (packet != null) {
    n = n + this.sendPacket(packet);
    packet = packet.addTo(packet);
    if (n > 40) { packet = null; }
  }
  return n;
};
var out = 0;
var s = new Scheduler();
s.currentId = 5;
var p = new Packet(null, 1, 1);
for (var i = 0; i < 300; i++) {
  out = out + s.schedule(p);
}
"#;

/// A shape transition AFTER the site's inline-cache entry was learned: the
/// entry must stop answering, and the store must take the VM's add path.
const IC_SHAPE_CHANGE_SRC: &str = r#"
var out = 0;
var o = { x: 1, y: 2 };
function wr(p, v) { p.x = v; }
for (var i = 0; i < 3; i++) { wr(o, i); }
o.z = 9;
for (var i = 0; i < 3; i++) { wr(o, i + 10); }
out = o.x * 100 + o.z;
"#;

/// Two shapes at ONE load site: the entry must not answer for the other
/// shape, and both reads must be exact. The shapes are visited in runs (not
/// alternating) so the monomorphic entry is exercised on both.
const IC_TWO_SHAPES_SRC: &str = r#"
var out = 0;
var a = { x: 1 };
var b = { x: 1, y: 2 };
function rd(o) { return o.x; }
for (var i = 0; i < 10; i++) { out = out + rd(a); }
for (var i = 0; i < 10; i++) { out = out + rd(b); }
"#;

/// Ordinary-object allocation: two `{}` literals are distinct objects with
/// canonical identity, and their own fields are independent.
const NEW_OBJECT_IDENTITY_SRC: &str = r#"
var out = 0;
function mk(v) { var o = {}; o.v = v; return o; }
var a = mk(1);
var b = mk(2);
out = (a === b) ? 0 : 1;
out = out * 10 + a.v;
out = out * 10 + b.v;
"#;

/// A Proxy receiver: the guarded load lane must decline (a Proxy instance
/// is branded, and its shape is not ordinary) and the VM must run the trap.
const PROXY_LOAD_SRC: &str = r#"
var out = 0;
var t = { a: 1 };
var p = new Proxy(t, { get: function (k) { return 99; } });
for (var i = 0; i < 3; i++) { out = out + p.a; }
"#;

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Regression locks for the Tier-1 baseline defects found 2026-12-13
// ---------------------------------------------------------------------------

/// Unary minus on a Float must flip the IEEE-754 sign bit. The emitter's
/// inline lane used an integer two's-complement `neg` on the payload bits,
/// which corrupts the exponent: every negative Float literal became a
/// different number (`-0.75` became `-6.0`), and any program built on
/// negative floating-point constants answered with a WRONG value (the
/// mandelbrot kernel printed 49110000 instead of 97350000).
const NEG_FLOAT_SRC: &str = r#"
var out = "";
var a = -0.75;
out += a;
out += " ";
out += -1.5;
out += " ";
out += -2.25;
out += " ";
out += ((0.0 + -0.75) === -0.75);
out += " ";
out += ((-1.5) * 2.0 === -3.0);
out += " ";
out += (a < -0.5);
out += " ";
out += (-a > 0.0);
out += " ";
out += (0.0 - 0.0 === 0.0);
out += " ";
var negzero = -0.0;
out += " ";
out += (1.0 / negzero < 0.0);
out += " ";
var i = -0;
out += (1.0 / i);
out += " ";
out += -(0.0 - 1.5);
"#;

/// The mandelbrot kernel, at a size that still exercises the same shapes:
/// negative Float constants, a compound loop condition mixing an Int compare
/// with a Float compare, and nested `let` blocks.
const MANDEL_SRC: &str = r#"
var W = 8, H = 8, MAX_ITER = 1000;
var X0 = -2.0, X1 = 0.5, Y0 = -1.25, Y1 = 1.25;
var checksum = 0;
var r = 0;
while (r < 50) {
  let j = 0;
  while (j < H) {
    let ci = Y0 + (j * (Y1 - Y0)) / H;
    let i = 0;
    while (i < W) {
      let cr = X0 + (i * (X1 - X0)) / W;
      let zr = 0.0;
      let zi = 0.0;
      let k = 0;
      while (k < MAX_ITER && (zr * zr + zi * zi) <= 4.0) {
        let tr = zr * zr - zi * zi + cr;
        zi = 2.0 * zr * zi + ci;
        zr = tr;
        k = k + 1;
      }
      checksum = checksum + k;
      i = i + 1;
    }
    j = j + 1;
  }
  r = r + 1;
}
var out = checksum;
"#;

/// A fannkuch-redux-flavoured permutation loop at a size that completes
/// quickly: array literals, dense element reads and writes, an odometer with
/// compound conditions, and a checksum that subtracts on odd iterations.
const FANNKUCH_SRC: &str = r#"
var N = 7;
var count = [0,0,0,0,0,0,0,0,0];
var perm = [0,0,0,0,0,0,0,0,0];
var maxflips = 0;
var checksum = 0;
var i = 0;
while (i < N) { count[i] = i; perm[i] = i; i = i + 1; }
var permcount = 1;
while (permcount <= 5040) {
  let flips = 0;
  let p0 = perm[0];
  if (p0 > 0) {
    let p = [0,0,0,0,0,0,0,0,0];
    let j = 0;
    while (j < N) { p[j] = perm[j]; j = j + 1; }
    while (p[0] > 0) {
      let n = p[0];
      let a = 0;
      let b = n;
      while (a < b) {
        let t = p[a]; p[a] = p[b]; p[b] = t;
        a = a + 1; b = b - 1;
      }
      flips = flips + 1;
    }
  }
  if (flips > maxflips) { maxflips = flips; }
  if (permcount % 2 == 0) { checksum = checksum + flips; }
  else { checksum = checksum - flips; }
  let k = N - 1;
  while (k > 0 && count[k] >= k) { count[k] = 0; k = k - 1; }
  count[k] = count[k] + 1;
  let first = perm[0];
  let m = 0;
  while (m < k) { perm[m] = perm[m + 1]; m = m + 1; }
  perm[k] = first;
  permcount = permcount + 1;
}
var out = checksum;
"#;

/// Dense array lanes answer element reads and writes directly; the exotic
/// cases (a hole, an out-of-bounds append, a non-array receiver) must still
/// reach the VM and answer exactly.
const ARRAY_LANE_SRC: &str = r#"
var out = "";
var p = [1,2,3,4,5];
out += p[0] + p[4];
out += " ";
p[2] = 30;
out += p[2];
out += " ";
var holes = new Array(3);
holes[1] = 7;
out += " " + holes[1] + "/" + (1 in holes) + "/" + (0 in holes);
out += " ";
out += holes[10];
out += " ";
var grow = [1];
grow[2] = 9;
out += " " + grow.length + "/" + grow[2];
out += " ";
var len = p.length;
out += " " + len;
out += " ";
var pushed = [];
pushed.push(4);
out += " " + pushed[0] + "/" + pushed.length;
out += " ";
var nested = [[1,2],[3,4]];
out += " " + nested[1][0];
"#;

#[test]
fn tier1_negative_float_negation_is_exact() {
    // Unary minus on a Float flips the IEEE-754 sign bit; an integer
    // two's-complement `neg` corrupts the exponent and every negative float
    // literal answers with a different number.
    let (_, s) = assert_parity(NEG_FLOAT_SRC, "neg-float");
    assert!(
        s.native_calls > 0 || s.functions_compiled > 0,
        "neg-float: no Tier-1 native execution happened"
    );
}

#[test]
fn tier1_mandelbrot_kernel_parity() {
    // The kernel whose checksum the broken negation lane corrupted.
    let (_, s) = assert_parity(MANDEL_SRC, "mandelbrot");
    // The VM's own answer for the reduced kernel: 50 frames x 16225.
    assert_eq!(show_mandel(), "811250", "sanity: the VM's own answer");
    assert!(
        s.native_calls > 0 || s.functions_compiled > 0,
        "mandelbrot: no Tier-1 native execution happened"
    );
}

#[test]
fn tier1_fannkuch_kernel_parity() {
    // The kernel that used to take minutes under Tier 1: its permutation
    // loop is array literals plus dense element reads and writes, all of
    // which the guarded array lanes answer without a per-element park.
    let (unit, s) = assert_parity(FANNKUCH_SRC, "fannkuch");
    let out = read_global_result(&unit, FANNKUCH_SRC);
    assert_eq!(out, Some("1428".to_string()), "fannkuch: Tier-1 checksum");
    assert!(
        s.native_calls > 0 || s.functions_compiled > 0,
        "fannkuch: no Tier-1 native execution happened"
    );
}

#[test]
fn tier1_array_lanes_are_exact() {
    // Dense reads/writes answer natively; holes, appends and length all stay
    // exact, whichever lane answers them.
    let (_, s) = assert_parity(ARRAY_LANE_SRC, "array-lane");
    assert!(
        s.native_calls > 0 || s.functions_compiled > 0,
        "array-lane: no Tier-1 native execution happened"
    );
}

/// The VM's own answer for [`MANDEL_SRC`], read back as a string.
fn show_mandel() -> String {
    let m = module_of(MANDEL_SRC);
    let mut vm = Interpreter::new();
    vm.run(&m).expect("vm");
    match read_global(&vm, "out") {
        Some(v) => show(&v),
        None => "none".to_string(),
    }
}

/// Run `src` on Tier 1 through the driver's own program path and read the
/// `out` binding back, rendered.
fn read_global_result(_unit: &CompiledUnit, src: &str) -> Option<String> {
    let m = module_of(src);
    let mut unit = CompiledUnit::compile(&m).expect("Tier-1 compile");
    let mut vm = Interpreter::new();
    unit.run_program(&mut vm).expect("tier1");
    read_global(&vm, "out").map(|v| show(&v))
}

#[test]
fn tier1_value_layout_is_discovered() {
    let layout = baseline::discover_value_layout();
    assert!(layout.is_some(), "the Value representation must be measurable");
    let l = layout.unwrap();
    assert_eq!(l.size, 32);
    // The tags must be pairwise distinct, or a guard could admit the wrong
    // variant.
    let tags = [
        l.tag_undefined,
        l.tag_null,
        l.tag_bool,
        l.tag_int,
        l.tag_float,
        l.tag_number,
        l.tag_string,
        l.tag_object,
        l.tag_symbol,
        l.tag_closure,
        l.tag_builtin,
        l.tag_tdz,
    ];
    for (i, t) in tags.iter().enumerate() {
        assert!(!tags[..i].contains(t), "duplicate Value tag {t:#x}");
    }
}

#[test]
fn tier1_fib_parity() {
    let (_, s) = assert_parity(FIB_SRC, "fib");
    // fib(18) is ~8k calls; every one of them must have been a native call.
    assert!(
        s.native_calls > 1000,
        "fib: expected native-to-native calls, got {}",
        s.native_calls
    );
    // The recursive body itself never transfers to the VM: the only VM
    // operations in the whole program are the entry prologue's property
    // installations, whose count does not grow with the recursion. Prove it
    // by re-running at a deeper recursion and requiring the same count.
    let (_, deep) = assert_parity(FIB_DEEP_SRC, "fib-deep");
    assert!(
        deep.native_calls > 4 * s.native_calls,
        "fib-deep: expected the call count to scale, got {} vs {}",
        deep.native_calls,
        s.native_calls
    );
    assert_eq!(
        s.vm_op_calls, deep.vm_op_calls,
        "fib: the VM-operation count must not grow with recursion depth \
         ({} at n=18, {} at n=22) — the hot path transferred to the VM",
        s.vm_op_calls, deep.vm_op_calls
    );
    eprintln!(
        "TIER1 fib: native_calls={} vm_ops={} (constant across depth)",
        s.native_calls, s.vm_op_calls
    );
}

#[test]
fn tier1_loop_parity() {
    assert_parity(LOOP_SRC, "loop");
}

#[test]
fn tier1_closure_parity() {
    let (unit, s) = assert_parity(CLOSURE_SRC, "closure");
    assert!(s.native_calls >= 50, "closure: 50 native calls expected");
}

#[test]
fn tier1_packet_parity() {
    let (unit, s) = assert_parity(PACKET_SRC, "packet");
    assert!(
        s.native_calls >= 20000,
        "packet: 20000 constructions expected, got {}",
        s.native_calls
    );
}

#[test]
fn tier1_guard_fail_getter_is_exact() {
    // The guarded own-data lane must decline for an accessor, and the shared
    // runtime handler must then run the getter on the VM: the answer is the
    // VM's answer, not a fabricated one.
    let (unit, s) = assert_parity(GETTER_SRC, "getter");
    assert!(
        s.vm_op_calls >= 5,
        "getter: the guard should have transferred to the VM, got {} vm ops",
        s.vm_op_calls
    );
}

/// The concat program with the string `+` replaced by a self-assign: the
/// realm bootstrap is identical, so a difference in the shared-handler call
/// count is exactly the cost of the four string adds.
const CONCAT_NOADD_SRC: &str = r#"
var s = "a";
var out = 0;
for (var i = 0; i < 4; i++) { s = s; }
out = s.length;
"#;

#[test]
fn tier1_guard_fail_string_concat_is_exact() {
    let (_, with) = assert_parity(CONCAT_SRC, "concat");
    let (_, without) = assert_parity(CONCAT_NOADD_SRC, "concat-noadd");
    // The four string adds are answered by the shared runtime handler (the
    // emitter has no string lane), and the answer is the VM's.
    assert!(
        with.helper_calls > without.helper_calls,
        "concat: the string adds must reach the runtime ({} handler calls with          the adds, {} without)",
        with.helper_calls,
        without.helper_calls
    );
}

// ---------------------------------------------------------------------------
// inlined ToNumeric / NumericStep scalar lanes (and their fallbacks)
// ---------------------------------------------------------------------------

#[test]
fn tier1_numeric_step_int_is_exact() {
    let (_, with) = assert_parity(NUMERIC_INT_SRC, "numeric-int");
    let (_, without) = assert_parity(NUMERIC_INT_NOINC_SRC, "numeric-int-noinc");
    // The step itself must cost no VM operation: the only difference between
    // the two programs is `i++` versus `i = i`.
    assert_eq!(
        with.vm_op_calls, without.vm_op_calls,
        "numeric-int: the Int step must be inlined ({} vm ops with the step, {} without)",
        with.vm_op_calls, without.vm_op_calls
    );
}

#[test]
fn tier1_numeric_step_float_is_exact() {
    let (_, with) = assert_parity(NUMERIC_FLOAT_SRC, "numeric-float");
    let (_, without) = assert_parity(NUMERIC_FLOAT_NOINC_SRC, "numeric-float-noinc");
    assert_eq!(
        with.vm_op_calls, without.vm_op_calls,
        "numeric-float: the Float step must be inlined ({} vm ops with the step, {} without)",
        with.vm_op_calls, without.vm_op_calls
    );
}

#[test]
fn tier1_numeric_step_decrement_is_exact() {
    let (_, with) = assert_parity(NUMERIC_DEC_SRC, "numeric-dec");
    let (_, without) = assert_parity(NUMERIC_DEC_NOINC_SRC, "numeric-dec-noinc");
    assert_eq!(
        with.vm_op_calls, without.vm_op_calls,
        "numeric-dec: the decrement must be inlined ({} vm ops with the step, {} without)",
        with.vm_op_calls, without.vm_op_calls
    );
}

#[test]
fn tier1_numeric_step_overflow_is_exact() {
    // `int_or_float` widens past i32::MAX; the VM and the inlined lane must
    // agree on the widened Float.
    let (_, with) = assert_parity(NUMERIC_OVERFLOW_SRC, "numeric-overflow");
    let (_, without) = assert_parity(NUMERIC_OVERFLOW_NOINC_SRC, "numeric-overflow-noinc");
    assert_eq!(
        with.vm_op_calls, without.vm_op_calls,
        "numeric-overflow: the widening step must be inlined ({} vm ops with the step, {} without)",
        with.vm_op_calls, without.vm_op_calls
    );
}

#[test]
fn tier1_to_numeric_string_fallback_is_exact() {
    // A string is not a numeric primitive: the guard must decline and the
    // shared runtime handler must perform the VM's exact ToNumeric.
    let (_, s) = assert_parity(NUMERIC_STRING_SRC, "numeric-string");
    assert!(
        s.vm_op_calls >= 1,
        "numeric-string: the string ToNumeric must reach the runtime, got {} vm ops",
        s.vm_op_calls
    );
}

#[test]
fn tier1_to_numeric_object_valueof_is_exact() {
    // An object runs guest code in ToPrimitive: the guard must decline and
    // the runtime handler must run the callback on the VM.
    let (_, s) = assert_parity(NUMERIC_OBJECT_SRC, "numeric-object");
    assert!(
        s.vm_op_calls >= 2,
        "numeric-object: the object ToNumeric must reach the runtime, got {} vm ops",
        s.vm_op_calls
    );
}

#[test]
fn tier1_to_numeric_bigint_is_exact() {
    // A BigInt is kept as-is by ToNumeric and stepped as a BigInt.
    let (_, s) = assert_parity(NUMERIC_BIGINT_SRC, "numeric-bigint");
    assert!(
        s.vm_op_calls >= 2,
        "numeric-bigint: the BigInt step must reach the runtime, got {} vm ops",
        s.vm_op_calls
    );
}

// ---------------------------------------------------------------------------
// the per-shape store-lane cache
// ---------------------------------------------------------------------------

#[test]
fn tier1_store_lane_two_shapes_is_exact() {
    let (_, s) = assert_parity(STORE_TWO_SHAPES_SRC, "store-two-shapes");
    assert!(
        s.native_calls > 0 || s.functions_compiled > 0,
        "store-two-shapes: no Tier-1 native execution happened"
    );
}

#[test]
fn tier1_store_lane_setter_declines() {
    // The accessor probe (now cached per shape) must still decline, and the
    // VM must run the real setter: `out` is the setter's effect.
    let (_, s) = assert_parity(STORE_SETTER_SRC, "store-setter");
    assert!(
        s.vm_op_calls >= 1,
        "store-setter: the accessor store must reach the runtime, got {} vm ops",
        s.vm_op_calls
    );
}

#[test]
fn tier1_store_lane_readonly_declines() {
    // A non-writable own data property must not be written through the
    // guarded lane; the VM's sloppy-mode silent failure is the answer.
    let (_, s) = assert_parity(STORE_READONLY_SRC, "store-readonly");
    assert!(
        s.vm_op_calls >= 1,
        "store-readonly: the non-writable store must reach the runtime, got {} vm ops",
        s.vm_op_calls
    );
}

// ---------------------------------------------------------------------------
// Richards components: guarded property lanes + ordinary allocation
// ---------------------------------------------------------------------------

#[test]
fn tier1_tcb_parity() {
    // The TaskControlBlock constructor (five own-field writes on a fresh
    // object, every one a shape transition) and the link walk run in Tier 1
    // with the VM's exact answer, and the inline cache answers the walk's
    // loads. The three method calls per step lower to `CallMethodConst`,
    // which the emitter performs as one VM operation (a pre-existing R5
    // limitation, measured in STATUS.md), so those transfer — the component
    // bodies' own guarded operations are what this lane set covers.
    let (_, s) = assert_parity(TCB_SRC, "tcb");
    assert!(
        s.native_calls > 0,
        "tcb: expected native-to-native calls, got {}",
        s.native_calls
    );
    assert!(
        s.ic_hits > 0,
        "tcb: the inline cache must answer the link walk, got {} hits",
        s.ic_hits
    );
}

#[test]
fn tier1_scheduler_parity() {
    // The Scheduler/Packet pair called directly: `schedule` walks a packet
    // list, `sendPacket` writes the scheduler's own counters and the
    // packet's fields, and `addTo` rewrites its own link — all guarded
    // own-data operations, all in Tier-1 bodies.
    let (_, s) = assert_parity(SCHED_SRC, "scheduler");
    assert!(
        s.native_calls > 0,
        "scheduler: expected native-to-native calls, got {}",
        s.native_calls
    );
    assert!(
        s.ic_hits > 0,
        "scheduler: the inline cache must answer the component loads, got {} hits",
        s.ic_hits
    );
}

#[test]
fn tier1_scheduler_method_form_parity() {
    // The same components in their faithful method form: exact parity, and
    // the Tier-1 frames around the VM-performed method calls are native.
    let (_, s) = assert_parity(SCHED_METHOD_SRC, "scheduler-method");
    assert!(
        s.native_calls > 0 || s.functions_compiled > 0,
        "scheduler-method: no Tier-1 native execution happened"
    );
}

#[test]
fn tier1_ic_shape_change_is_exact() {
    // A shape transition after the entry was learned: the entry must stop
    // answering and the store must take the VM's add path — the value that
    // lands is the VM's, and the stale slot is never written.
    let (_, s) = assert_parity(IC_SHAPE_CHANGE_SRC, "ic-shape-change");
    assert!(
        s.ic_hits > 0,
        "ic-shape-change: the pre-transition stores must hit the cache, got {}",
        s.ic_hits
    );
}

#[test]
fn tier1_ic_two_shapes_one_site_is_exact() {
    // One site, two shapes, alternating: a monomorphic entry must not answer
    // for the other shape, and both reads must be exact.
    let (_, s) = assert_parity(IC_TWO_SHAPES_SRC, "ic-two-shapes");
    assert!(
        s.ic_hits > 0,
        "ic-two-shapes: the repeated shape must hit the cache, got {}",
        s.ic_hits
    );
}

#[test]
fn tier1_inherited_method_cache_rechecks_prototypes() {
    let src = r#"
function A() {}
A.prototype.run = function () { return this.n + 1; };
var a = new A();
a.n = 10;
var out = 0;
function invoke(o) { return o.run(); }
for (var i = 0; i < 16; i++) { out += invoke(a); }
A.prototype.run = function () { return this.n + 3; };
out += invoke(a);
a.run = function () { return this.n + 5; };
out += invoke(a);
"#;
    let (_, stats) = assert_parity(src, "inherited-method-cache");
    assert!(stats.native_calls > 0, "expected native calls");
}

#[test]
fn tier1_cached_property_rechecks_after_descriptor_changes() {
    // Warm the same load/store sites before replacing a data field with
    // an accessor. The next operations must invoke the accessor exactly once.
    let src = r#"
var hits = 0;
var obj = { x: 1 };
function read(o) { return o.x; }
function write(o, v) { o.x = v; }
var out = 0;
for (var i = 0; i < 12; i++) {
  write(obj, i);
  out += read(obj);
}
Object.defineProperty(obj, "x", {
  get: function () { hits++; return 40; },
  set: function (v) { hits += v; },
  configurable: true
});
write(obj, 3);
out += read(obj) + hits;
"#;
    let (_, stats) = assert_parity(src, "cached-property-descriptor-change");
    assert!(stats.ic_hits > 0, "expected warmed property caches");
    assert!(stats.vm_op_calls > 0, "accessors must reach the runtime");
}

#[test]
fn tier1_new_object_identity_is_exact() {
    // Two `{}` literals are distinct objects with canonical identity, and
    // their own fields are independent — the allocation is the shared heap's.
    let (_, s) = assert_parity(NEW_OBJECT_IDENTITY_SRC, "new-object-identity");
    assert!(
        s.native_calls > 0 || s.functions_compiled > 0,
        "new-object-identity: no Tier-1 native execution happened"
    );
}

#[test]
fn tier1_load_lane_proxy_declines() {
    // A Proxy receiver is branded and non-ordinary: the guarded load lane
    // must decline and the VM must run the trap, so `out` is the trap's
    // answer (99 per read), not the target's field.
    let (_, s) = assert_parity(PROXY_LOAD_SRC, "proxy-load");
    assert!(
        s.vm_op_calls >= 3,
        "proxy-load: the proxy reads must reach the runtime, got {} vm ops",
        s.vm_op_calls
    );
}

#[test]
fn tier1_unverified_bytecode_is_rejected() {
    // A structurally malformed function must never reach the emitter.
    let mut m = module_of(FIB_SRC);
    let f = &mut m.functions[0];
    // Point a terminator at a block that does not exist.
    if let Some(b) = f.blocks.first_mut() {
        if let Some(i) = b.instrs.first_mut() {
            *i = jx_ir::vm::opcodes::Instr::Jmp { target: 9999 };
        }
    }
    assert!(verify_module(&m).is_err(), "the verifier must reject this");
    assert!(
        CompiledUnit::compile(&m).is_err(),
        "Tier-1 must refuse unverified bytecode"
    );
}

#[test]
fn tier1_compile_cost_is_measured() {
    let m = module_of(PACKET_SRC);
    let started = Instant::now();
    let unit = CompiledUnit::compile(&m).expect("compile");
    let wall = started.elapsed();
    let s = unit.stats();
    assert!(s.functions_compiled >= 1);
    assert!(s.code_bytes > 0);
    // Evidence line (also the report's compile-overhead number).
    eprintln!(
        "TIER1 compile: {} functions ({} declined), {} code bytes, {:?} wall",
        s.functions_compiled, s.functions_declined, s.code_bytes, wall
    );
}

#[test]
fn tier1_native_address_maps_to_bytecode_pc() {
    // The native-code-address -> bytecode-PC map must resolve an address
    // inside a compiled function back to the instruction that produced it.
    let m = module_of(FIB_SRC);
    let unit = CompiledUnit::compile(&m).expect("compile");
    let mut found = false;
    for fid in 0..m.functions.len() as u32 {
        if let Some(entry) = unit.entry_of(fid as usize) {
            // One byte into the first lowered instruction: the address must
            // resolve back to that instruction's bytecode PC.
            let map = unit.pc_map_of(fid as usize);
            if let Some(&(at, pc)) = map.first() {
                if let Some(got) = unit.pc_of_address(fid as usize, entry + at + 1) {
                    assert_eq!(got, pc, "fid {fid}: address resolved to the wrong PC");
                    assert!(m.functions[fid as usize].instr_at(got).is_some());
                    found = true;
                }
            }
        }
    }
    assert!(found, "no compiled function resolved a native address to a PC");
}

#[test]
fn tier1_default_behaviour_is_unchanged() {
    // With the flag unset the subsystem must not run at all.
    if std::env::var_os(baseline::ENV_FLAG).is_none() {
        assert!(!baseline::is_enabled());
    }
}

// ---------------------------------------------------------------------------
// performance evidence (min-of-5, same process, interleaved)
// ---------------------------------------------------------------------------

fn bench(label: &str, src: &str, reps: u32) {
    // See `PARITY_LOCK`: the counters are process-global, so the
    // before/after window must be exclusive of every other Tier-1 run.
    let _serial = PARITY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let m = module_of(src);
    let mut unit = CompiledUnit::compile(&m).expect("compile");
    let before = unit.stats();
    let mut vm_best = f64::MAX;
    let mut t1_best = f64::MAX;
    for _ in 0..5 {
        let mut vm = Interpreter::new();
        let t = Instant::now();
        vm.run(&m).expect("vm");
        let e = t.elapsed().as_secs_f64();
        vm_best = vm_best.min(e);

        let mut vm2 = Interpreter::new();
        let t = Instant::now();
        unit.run_program(&mut vm2).expect("tier1");
        let e = t.elapsed().as_secs_f64();
        t1_best = t1_best.min(e);
    }
    let after = unit.stats();
    let s = delta(&before, &after);
    let a = read_global(&{
        let mut vm = Interpreter::new();
        vm.run(&m).expect("vm");
        vm
    }, "out");
    let b = read_global(&{
        let mut vm = Interpreter::new();
        unit.run_program(&mut vm).expect("tier1");
        vm
    }, "out");
    assert_eq!(a.as_ref().map(show), b.as_ref().map(show), "{label}: parity");
    eprintln!(
        "TIER1 bench {label}: vm={:.4}s tier1={:.4}s speedup={:.2}x (reps={reps}) \
         native_calls={} vm_ops={} helper_calls={} guard_misses={} ic_hits={} gc_polls={} gc_collections={} \
         code_bytes={} compile_us={}",
        vm_best,
        t1_best,
        vm_best / t1_best,
        s.native_calls,
        s.vm_op_calls,
        s.helper_calls,
        s.guard_misses,
        s.ic_hits,
        s.gc_polls,
        s.gc_collections,
        after.code_bytes,
        after.compile_nanos / 1000,
    );
}

#[test]
fn tier1_bench_fib() {
    bench("fib", FIB_SRC, 3);
}

#[test]
fn tier1_bench_loop() {
    bench("loop", LOOP_SRC, 1);
}

#[test]
fn tier1_bench_packet() {
    bench("packet", PACKET_SRC, 1);
}

#[test]
fn tier1_bench_tcb() {
    bench("tcb", TCB_SRC, 1);
}

#[test]
fn tier1_bench_scheduler() {
    bench("scheduler", SCHED_SRC, 1);
}

#[test]
fn tier1_bench_scheduler_method() {
    bench("scheduler-method", SCHED_METHOD_SRC, 1);
}

#[test]
fn tier1_object_ref_is_usable() {
    // Sanity: the heap handles the ordinary objects the Packet benchmark
    // builds, and the guarded lane reads them back.
    let mut vm = Interpreter::new();
    let o = vm.vm_new_object().expect("object");
    let Value::Object(ObjectRef(_)) = o else {
        panic!("expected an object");
    };
    let _ = Rc::new(0);
}



// ---------------------------------------------------------------------------
// BASELINE R8 — native try/catch/finally (the VM handler table as the source
// of truth). Every program below runs twice — once on the JX-VM alone and
// once through Tier 1 — and the two outcomes must be identical: the same
// completion value, or the same uncaught error. The suite also proves the
// exception path really is native: the handler-carrying functions are
// compiled (not declined to the VM), and a guarded region that never throws
// costs no VM operation per iteration.
// ---------------------------------------------------------------------------

/// The VM alone, capturing an uncaught exception instead of panicking.
fn vm_outcome(src: &str) -> Result<Value, String> {
    let m = module_of(src);
    let mut vm = Interpreter::new();
    vm.run(&m)
}

/// Tier 1, capturing an uncaught exception instead of panicking.
fn tier1_outcome(src: &str) -> (Result<Value, String>, CompiledUnit, baseline::BaselineStats) {
    let m = module_of(src);
    let mut unit = CompiledUnit::compile(&m).expect("Tier-1 compile");
    let before = unit.stats();
    let mut vm = Interpreter::new();
    let entry_fid = m.entry;
    let Some(entry) = unit.entry_of(entry_fid as usize) else {
        let result = unit.run_program(&mut vm);
        let after = unit.stats();
        return (result, unit, delta(&before, &after));
    };
    let callee = Value::Closure {
        func: entry_fid as usize,
        env: 0,
    };
    vm.prepare_call(&m, callee, Value::Undefined, None, Vec::new()).expect("prepare_call");
    unit.pending_native.borrow_mut().push(baseline::NativePending::default());
    let (status, result, thrown, unobserved) = unit.call_native(&mut vm, entry);
    let r = unit.finish_native(&mut vm, status, result, thrown, entry_fid, unobserved);
    let after = unit.stats();
    (r, unit, delta(&before, &after))
}

/// Run tier1 with debug to see what's happening
fn tier1_debug(src: &str) {
    let m = module_of(src);
    let mut unit = CompiledUnit::compile(&m).expect("Tier-1 compile");
    let mut vm = Interpreter::new();
    let entry_fid = m.entry;
    let Some(entry) = unit.entry_of(entry_fid as usize) else {
        eprintln!("MARKER: No native entry for main");
        return;
    };
    let callee = Value::Closure {
        func: entry_fid as usize,
        env: 0,
    };
    vm.prepare_call(&m, callee, Value::Undefined, None, Vec::new()).expect("prepare_call");
    unit.pending_native.borrow_mut().push(baseline::NativePending::default());
    eprintln!("MARKER: Before call_native");
    let (status, result, thrown, unobserved) = unit.call_native(&mut vm, entry);
    eprintln!("MARKER: After call_native status={} result={:?} thrown={:?} unobserved={}", status, result, thrown, unobserved);
    let _ = unit.finish_native(&mut vm, status, result, thrown, entry_fid, unobserved);
    eprintln!("MARKER: After finish_native");
    
    // Now run the actual program through run_program
    let m2 = module_of(src);
    let mut unit2 = CompiledUnit::compile(&m2).expect("Tier-1 compile 2");
    let mut vm2 = Interpreter::new();
    let before = unit2.stats();
    let r = unit2.run_program(&mut vm2);
    let after = unit2.stats();
    use jx_ir::backend::baseline::BaselineStats;
    let delta = BaselineStats {
        functions_compiled: after.functions_compiled,
        functions_declined: after.functions_declined,
        code_bytes: after.code_bytes,
        compile_nanos: after.compile_nanos,
        helper_calls: after.helper_calls - before.helper_calls,
        vm_op_calls: after.vm_op_calls - before.vm_op_calls,
        native_calls: after.native_calls - before.native_calls,
        gc_polls: after.gc_polls - before.gc_polls,
        gc_collections: after.gc_collections - before.gc_collections,
        guard_misses: after.guard_misses - before.guard_misses,
        bailouts: after.bailouts - before.bailouts,
        ic_hits: after.ic_hits - before.ic_hits,
        native_lex_hits: after.native_lex_hits - before.native_lex_hits,
    };
    eprintln!("MARKER: run_program: {:?}", r);
    eprintln!("MARKER: run_program stats: native_calls={} vm_op_calls={} helper_calls={}", delta.native_calls, delta.vm_op_calls, delta.helper_calls);
}

/// Assert VM and Tier-1 produce the *same outcome* — the same value, or the
/// same uncaught error — and that native code ran. Returns the unit and the
/// per-run counter delta.
fn assert_exact(src: &str, label: &str) -> (CompiledUnit, baseline::BaselineStats) {
    let _serial = PARITY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let vm_r = vm_outcome(src);
    let (t1_r, unit, stats) = tier1_outcome(src);
    match (&vm_r, &t1_r) {
        (Ok(a), Ok(b)) => assert_eq!(show(a), show(b), "{label}: VM and Tier-1 disagree"),
        (Err(a), Err(b)) => assert_eq!(a, b, "{label}: uncaught errors differ"),
        (a, b) => panic!("{label}: one path threw and the other did not: {a:?} vs {b:?}"),
    }
    assert!(
        stats.native_calls > 0 || stats.functions_compiled > 0,
        "{label}: no Tier-1 native execution happened"
    );
    (unit, stats)
}

/// Assert VM and Tier-1 agree on the program's *observable result*, not just
/// its completion kind: the global `out` binding must be identical, and
/// native code must have executed the body.
///
/// The completion value of a script is almost always `undefined`, so
/// [`assert_exact`] alone can pass while the two paths compute different
/// results. Reading `out` back out of each realm makes the comparison the
/// one a user would observe.
fn assert_out_exact(src: &str, label: &str) -> (CompiledUnit, baseline::BaselineStats) {
    let _serial = PARITY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let m = module_of(src);
    // --- the VM alone ------------------------------------------------------
    let mut vm_a = Interpreter::new();
    let vm_r = vm_a.run(&m);
    let vm_out = read_global(&vm_a, "out").map(|v| content_of(&mut vm_a, &v));
    let vm_done = vm_r.as_ref().ok().map(|v| content_of(&mut vm_a, v));
    // --- Tier 1 ------------------------------------------------------------
    let mut unit = CompiledUnit::compile(&m).expect("Tier-1 compile");
    let before = unit.stats();
    let mut vm_b = Interpreter::new();
    let t1_r = unit.run_program(&mut vm_b);
    let t1_out = read_global(&vm_b, "out").map(|v| content_of(&mut vm_b, &v));
    let t1_done = t1_r.as_ref().ok().map(|v| content_of(&mut vm_b, v));
    let stats = delta(&before, &unit.stats());
    match (&vm_r, &t1_r) {
        (Ok(_), Ok(_)) => assert_eq!(vm_done, t1_done, "{label}: VM and Tier-1 disagree"),
        (Err(a), Err(b)) => assert_eq!(a, b, "{label}: uncaught errors differ"),
        (a, b) => panic!("{label}: one path threw and the other did not: {a:?} vs {b:?}"),
    }
    assert_eq!(
        vm_out, t1_out,
        "{label}: VM computed {vm_out:?} but Tier 1 computed {t1_out:?}"
    );
    assert!(
        stats.native_calls > 0 || stats.functions_compiled > 0,
        "{label}: no Tier-1 native execution happened"
    );
    (unit, stats)
}

/// The entry function must be compiled natively — a decline would silently
/// answer through the VM, which is not a Tier-1 success. Weaker than
/// [`assert_all_compiled`]: for programs that legitimately decline *some*
/// function (a generator, whose body parks and resumes through VM
/// continuation state).
fn assert_entry_compiled(src: &str, label: &str) {
    let m = module_of(src);
    let unit = CompiledUnit::compile(&m).expect("Tier-1 compile");
    assert!(
        unit.entry_of(m.entry as usize).is_some(),
        "{label}: the entry function was declined to the VM"
    );
}

/// A program whose every function carries a handler table must be compiled
/// natively — a decline would silently answer through the VM, which is not a
/// Tier-1 success.
fn assert_all_compiled(src: &str, label: &str) {
    let unit = CompiledUnit::compile(&module_of(src)).expect("Tier-1 compile");
    let s = unit.stats();
    assert_eq!(
        s.functions_declined, 0,
        "{label}: {} of {} functions were declined to the VM",
        s.functions_declined,
        s.functions_compiled + s.functions_declined
    );
}

/// try/catch: the catch binds the exact thrown value.
const TRY_CATCH_SRC: &str = r#"
var out = 0;
try { throw 42; } catch (e) { out = e; }
"#;

/// try/finally on the normal path: the finally runs once.
const TRY_FINALLY_SRC: &str = r#"
var out = 0;
try { out = 1; } finally { out = out + 10; }
"#;

/// try/catch/finally: catch first, then the finally on the normal path out.
const TRY_CATCH_FINALLY_SRC: &str = r#"
var out = "";
try { throw "x"; } catch (e) { out += "c" + e; } finally { out += "f"; }
"#;

/// A return through a finally: the finally runs, the return survives.
const RETURN_FINALLY_SRC: &str = r#"
function f() { try { return 1; } finally { } }
var out = f();
"#;

/// A return inside the finally overrides the try's completion.
const RETURN_IN_FINALLY_SRC: &str = r#"
function f() { try { return 1; } finally { return 2; } }
var out = f();
"#;

/// A throw inside the finally replaces a pending return.
const THROW_IN_FINALLY_SRC: &str = r#"
function f() { try { return 1; } finally { throw 9; } }
var out = 0;
try { f(); } catch (e) { out = "t" + e; }
"#;

/// Nested try/catch with a rethrow from the inner catch.
const NESTED_RETHROW_SRC: &str = r#"
var out = "";
try { try { throw "i"; } catch (e) { throw e + "-c"; } } catch (x) { out = x; }
"#;

/// The catch parameter shadows an outer binding for the clause's duration.
const CATCH_SHADOW_SRC: &str = r#"
var e = "outer";
var out = "";
try { throw "inner"; } catch (e) { out = e; } finally { out += "|" + e; }
"#;

/// The caught value is the thrown OBJECT, identity included.
const THROW_OBJECT_SRC: &str = r#"
var err = { code: 42 };
var out = 0;
try { throw err; } catch (x) { out = (x === err) ? x.code : -1; }
"#;

/// An exception thrown by a callee crosses the Tier-1 frame boundary with
/// its identity, and is caught by the caller's handler.
const CROSS_FRAME_SRC: &str = r#"
function inner() { throw { m: 7 }; }
var out = 0;
try { inner(); } catch (x) { out = x.m; }
"#;

/// A break out of a try body runs the covering finally, then transfers.
const BREAK_FINALLY_SRC: &str = r#"
var out = "";
for (var i = 0; i < 3; i++) { try { if (i === 1) break; out += i; } finally { out += "f"; } }
"#;

/// A continue out of a try body runs the covering finally, then transfers.
const CONTINUE_FINALLY_SRC: &str = r#"
var out = "";
for (var i = 0; i < 3; i++) { try { if (i === 1) continue; out += i; } finally { out += "f"; } }
"#;

/// for-of abrupt completion: the iterator is closed, then the finally runs.
const FOR_OF_FINALLY_SRC: &str = r#"
var out = "";
for (var v of [1, 2, 3]) { try { if (v === 2) break; out += v; } finally { out += "F"; } }
"#;

/// Nested finallys run inner-to-outer, exactly once each.
const NESTED_FINALLY_SRC: &str = r#"
function f() {
  var s = "";
  try { try { return 1; } finally { s += "A"; } } finally { s += "B"; }
  return s;
}
var out = f();
"#;

/// A throw whose operation is performed by the shared runtime handler (a
/// property read on null): the exact value reaches the native catch.
const PARKED_THROW_SRC: &str = r#"
var out = 0;
try { null.x; } catch (e) { out = "caught"; }
"#;

/// An exception from a getter (guest code run by the VM) is caught natively.
const GETTER_THROW_SRC: &str = r#"
var o = {};
Object.defineProperty(o, "p", { get: function () { throw "g"; } });
var out = "";
try { o.p; } catch (e) { out = "got:" + e; } finally { out += "|f"; }
"#;

/// A constructor with try/catch/finally: the instance survives the catch.
const CTOR_TRY_SRC: &str = r#"
function C() { try { throw 5; } catch (e) { this.x = e; } }
var c = new C();
var out = c.x;
"#;

/// A finally that itself parks (a builtin call) with a suspended return.
const FINALLY_PARKS_SRC: &str = r#"
function f() { try { return 1; } finally { print("cleanup"); } }
var out = f();
"#;

/// A deep recursion where every frame catches and rethrows.
const RECURSIVE_RETHROW_SRC: &str = r#"
var log = [];
function f(n) { try { if (n === 0) throw "deep"; f(n - 1); } catch (e) { log.push(e); throw e; } }
try { f(5); } catch (e) { }
var out = log.length;
"#;

/// A guarded region in a hot loop: the catch fires once, the loop body never
/// transfers to the VM.
const GUARDED_LOOP_SRC: &str = r#"
var out = 0;
for (var i = 0; i < 1000; i++) { try { if (i === 500) throw i; out += 1; } catch (e) { out = e; } }
"#;

/// An uncaught exception: the same error string and the same failure.
const UNCAUGHT_SRC: &str = r#"
try { throw 1; } catch (e) { try { throw 2; } finally { } }
"#;

/// A suspended return holding an object, with allocation (and therefore
/// collection pressure) inside the finally body.
const GC_FINALLY_SRC: &str = r#"
function mk(v) { return { v: v }; }
function f() { var o = mk(7); try { return o; } finally { for (var i = 0; i < 200; i++) { mk(i); } } }
var out = f().v;
"#;

#[test]
fn tier1_try_catch_is_native_and_exact() {
    let (_, s) = assert_exact(TRY_CATCH_SRC, "try/catch");
    assert_all_compiled(TRY_CATCH_SRC, "try/catch");
    assert!(s.native_calls > 0 || s.functions_compiled > 0);
}

#[test]
fn tier1_try_finally_is_native_and_exact() {
    assert_exact(TRY_FINALLY_SRC, "try/finally");
    assert_all_compiled(TRY_FINALLY_SRC, "try/finally");
}

#[test]
fn tier1_try_catch_finally_is_native_and_exact() {
    assert_exact(TRY_CATCH_FINALLY_SRC, "try/catch/finally");
    assert_all_compiled(TRY_CATCH_FINALLY_SRC, "try/catch/finally");
}

#[test]
fn tier1_return_through_finally_is_exact() {
    assert_exact(RETURN_FINALLY_SRC, "return/finally");
    assert_all_compiled(RETURN_FINALLY_SRC, "return/finally");
}

#[test]
fn tier1_return_in_finally_overrides() {
    let (_, s) = assert_exact(RETURN_IN_FINALLY_SRC, "return-in-finally");
    assert_all_compiled(RETURN_IN_FINALLY_SRC, "return-in-finally");
    // The overriding return is a native completion, not a VM transfer.
    assert!(s.native_calls > 0);
}

#[test]
fn tier1_throw_in_finally_replaces_return() {
    assert_exact(THROW_IN_FINALLY_SRC, "throw-in-finally");
    assert_all_compiled(THROW_IN_FINALLY_SRC, "throw-in-finally");
}

#[test]
fn tier1_nested_rethrow_is_exact() {
    assert_exact(NESTED_RETHROW_SRC, "nested-rethrow");
    assert_all_compiled(NESTED_RETHROW_SRC, "nested-rethrow");
}

#[test]
fn tier1_catch_param_shadows() {
    assert_exact(CATCH_SHADOW_SRC, "catch-shadow");
    assert_all_compiled(CATCH_SHADOW_SRC, "catch-shadow");
}

#[test]
fn tier1_thrown_object_identity_is_preserved() {
    assert_exact(THROW_OBJECT_SRC, "throw-object");
    assert_all_compiled(THROW_OBJECT_SRC, "throw-object");
}

#[test]
fn tier1_exception_crosses_tier1_frames() {
    // First, debug the direct call path
    tier1_debug(CROSS_FRAME_SRC);
    
    let (_, s) = assert_exact(CROSS_FRAME_SRC, "cross-frame");
    assert_all_compiled(CROSS_FRAME_SRC, "cross-frame");
    // The callee's throw left its frame natively and was caught by the
    // caller's handler: at least one native-to-native call happened.
    eprintln!("DBG cross-frame: native_calls={} vm_op_calls={} helper_calls={}", s.native_calls, s.vm_op_calls, s.helper_calls);
    assert!(s.native_calls > 0, "the throw must cross native frames");
}

#[test]
fn tier1_break_through_finally_is_exact() {
    assert_exact(BREAK_FINALLY_SRC, "break-finally");
    assert_all_compiled(BREAK_FINALLY_SRC, "break-finally");
}

#[test]
fn tier1_continue_through_finally_is_exact() {
    assert_exact(CONTINUE_FINALLY_SRC, "continue-finally");
    assert_all_compiled(CONTINUE_FINALLY_SRC, "continue-finally");
}

#[test]
fn tier1_for_of_finally_is_exact() {
    assert_exact(FOR_OF_FINALLY_SRC, "for-of-finally");
}

#[test]
fn tier1_nested_finallys_run_inner_to_outer() {
    assert_exact(NESTED_FINALLY_SRC, "nested-finally");
    assert_all_compiled(NESTED_FINALLY_SRC, "nested-finally");
}

#[test]
fn tier1_parked_throw_reaches_native_catch() {
    // The throwing operation is performed by the shared runtime handler; the
    // exact value must still reach the native catch (not a rendered string).
    let (_, s) = assert_exact(PARKED_THROW_SRC, "parked-throw");
    assert!(s.vm_op_calls >= 1, "the property read must have parked");
}

#[test]
fn tier1_getter_throw_is_caught_natively() {
    assert_exact(GETTER_THROW_SRC, "getter-throw");
}

#[test]
fn tier1_constructor_try_catch_is_exact() {
    assert_exact(CTOR_TRY_SRC, "ctor-try");
    assert_all_compiled(CTOR_TRY_SRC, "ctor-try");
}

#[test]
fn tier1_finally_that_parks_is_exact() {
    assert_exact(FINALLY_PARKS_SRC, "finally-parks");
    assert_all_compiled(FINALLY_PARKS_SRC, "finally-parks");
}

#[test]
fn tier1_recursive_rethrow_is_exact() {
    let (_, s) = assert_exact(RECURSIVE_RETHROW_SRC, "recursive-rethrow");
    assert!(s.native_calls > 0);
}

#[test]
fn tier1_guarded_region_costs_no_vm_op_per_iteration() {
    let (_, s) = assert_exact(GUARDED_LOOP_SRC, "guarded-loop");
    assert_all_compiled(GUARDED_LOOP_SRC, "guarded-loop");
    // 1000 iterations, one throw: the guarded region and the catch dispatch
    // are native, so the VM-operation count is the entry prologue's, not the
    // loop's.
    assert!(
        s.vm_op_calls < 10,
        "guarded-loop: the loop body transferred to the VM {} times",
        s.vm_op_calls
    );
}

#[test]
fn tier1_uncaught_exception_is_exact() {
    let (_, _s) = assert_exact(UNCAUGHT_SRC, "uncaught");
}

#[test]
fn tier1_gc_during_finally_is_exact() {
    assert_exact(GC_FINALLY_SRC, "gc-finally");
    assert_all_compiled(GC_FINALLY_SRC, "gc-finally");
}

// ---------------------------------------------------------------------------
// R8 extension — completion-kind and park-parity battery.
//
// Every program below runs twice (JX-VM alone, then Tier 1) and requires the
// *observable result* — the global `out` binding, not just the completion
// kind — to be identical, plus the same exit outcome. The battery covers the
// ECMAScript completion model the VM's `plan_unwind` implements: finally
// exactly-once on every completion kind, exception identity, abrupt
// completions through labeled/nested control flow, and a parked operation
// whose side effects must happen exactly once (no replay).
// ---------------------------------------------------------------------------

/// finally exactly-once on every completion kind — normal, throw (caught),
/// return, break, continue — counted by a side effect. Each finally block
/// runs once per entry into its try: `b,f | b,c,f | b,f | b,f | b,f | b,f`.
const FINALLY_ONCE_SRC: &str = r#"
var log = [];
function bump(t) { log.push(t); }
function normal() { try { bump("b"); } finally { bump("f"); } }
function thrown() { try { bump("b"); throw "e"; } catch (e) { bump("c"); } finally { bump("f"); } }
function ret() { try { bump("b"); return 1; } finally { bump("f"); } }
function loopbreak() { for (var i = 0; i < 2; i++) { try { bump("b"); if (i === 0) break; } finally { bump("f"); } } }
function loopcont() { for (var i = 0; i < 2; i++) { try { bump("b"); if (i === 0) continue; } finally { bump("f"); } } }
normal(); thrown(); ret(); loopbreak(); loopcont();
var out = log.join(",");
"#;

/// The catch binding is optional, and the binding is scoped to the clause.
const OPTIONAL_CATCH_SRC: &str = r#"
var out = "";
try { throw 1; } catch { out = "nobind"; }
try { throw 2; } catch (e) { out += "|" + e; }
"#;

/// Every throwable value reaches the catch with its exact type and identity
/// of representation (including `-0`, `NaN` and `null`).
const THROW_VALUES_SRC: &str = r#"
var out = [];
var vals = [undefined, null, "s", 0, false, 1.5, -0, NaN];
for (var i = 0; i < vals.length; i++) { try { throw vals[i]; } catch (e) { out.push(typeof e + ":" + ("" + e)); } }
out = out.join("|");
"#;

/// A finally that contains its own try/catch, itself throwing.
const FINALLY_NESTED_TRY_SRC: &str = r#"
var out = "";
try { try { throw "a"; } finally { try { throw "b"; } catch (x) { out += "f" + x; } } } catch (e) { out += "|c" + e; }
"#;

/// Labeled continue and labeled break out of a nested try, each running the
/// covering finally exactly once on the way out.
const LABELED_FINALLY_SRC: &str = r#"
var out = "";
outer: for (var i = 0; i < 3; i++) {
  for (var j = 0; j < 3; j++) { try { if (j === 1) continue outer; if (i === 2) break outer; out += i + "" + j; } finally { out += "."; } }
}
"#;

/// An exception crosses TWO Tier-1 frames, each with its own finally, which
/// run inner-to-outer before the caller's catch.
const CROSS_FRAME_FINALLY_SRC: &str = r#"
var log = [];
function inner() { try { throw { m: 7 }; } finally { log.push("i"); } }
function outer() { try { inner(); } finally { log.push("o"); } }
var out = "";
try { outer(); } catch (e) { out = "c" + e.m; } finally { log.push("t"); }
out = out + " " + log.join(",");
"#;

/// for-of abrupt completion by RETURN: the iterator is closed (its `return`
/// method runs once) and the finally runs once, then the return survives.
const FOR_OF_RETURN_SRC: &str = r#"
var closed = 0;
var it = { i: 0, next: function () { return this.i < 3 ? { value: this.i++, done: false } : { value: undefined, done: true }; }, return: function (v) { closed++; return { done: true }; } };
it[Symbol.iterator] = function () { return this; };
function f() { for (var v of it) { try { if (v === 1) return "r" + v; } finally { closed += 10; } } return "n"; }
var out = f() + ":" + closed;
"#;

/// switch `break`/`continue` out of a try body run the covering finally.
const SWITCH_BREAK_SRC: &str = r#"
var out = "";
for (var i = 0; i < 3; i++) {
  try { switch (i) { case 0: out += "a"; break; case 1: out += "b"; continue; default: out += "c"; } out += "s" + i; }
  finally { out += "."; }
}
"#;

/// An exception from a builtin's guest callback (`forEach`) crosses back into
/// the native frame's handler, and the finally still runs.
const CALLBACK_THROW_SRC: &str = r#"
var out = "";
try { [1, 2, 3].forEach(function (v) { if (v === 2) throw "cb" + v; out += v; }); }
catch (e) { out += "|" + e; } finally { out += "|f"; }
"#;

/// Five nested finallys on a throw path: inner-to-outer, exactly once each,
/// then the catch, then the outermost finally.
const DEEP_FINALLY_SRC: &str = r#"
var s = "";
try { try { try { try { try { throw "d"; } finally { s += 1; } } finally { s += 2; } } finally { s += 3; } } finally { s += 4; } } catch (e) { s += "c"; } finally { s += 5; }
var out = s;
"#;

/// A getter that throws is performed by the shared runtime handler (the park)
/// and must run exactly once per read — a replay would double the side
/// effect. The second read answers `2` because the getter is re-entered
/// once, not twice.
const PARKED_GETTER_ONCE_SRC: &str = r#"
var calls = 0;
var o = {};
Object.defineProperty(o, "p", { get: function () { calls++; if (calls > 1) return 2; throw "boom"; } });
var out = "";
try { out += o.p; } catch (e) { out += "c" + e; }
try { out += o.p; } catch (e) { out += "c" + e; }
out += " calls=" + calls;
"#;

/// A `valueOf` that throws during an arithmetic coercion: performed on the
/// VM, exactly once, with the exception caught natively.
const PARKED_VALUEOF_ONCE_SRC: &str = r#"
var calls = 0;
var o = { valueOf: function () { calls++; if (calls === 1) throw "v"; return 5; } };
var out = "";
try { out = o * 2; } catch (e) { out += "c" + e; }
out += " calls=" + calls;
"#;

/// A Proxy trap that throws, caught natively, with the trap called exactly
/// once per read.
const PARKED_PROXY_THROW_SRC: &str = r#"
var calls = 0;
var p = new Proxy({}, { get: function (t, k) { calls++; if (k === "x") throw "px"; return 1; } });
var out = "";
try { out += p.x; } catch (e) { out += "c" + e; }
try { out += p.y; } catch (e) { out += "c" + e; }
out += " calls=" + calls;
"#;

/// A catch clause that throws, with a finally: the finally runs once, then
/// the outer catch sees the *replacement* value.
const RETHROW_AFTER_FINALLY_SRC: &str = r#"
var out = "";
try { try { throw 1; } catch (e) { throw e + 1; } finally { out += "f"; } } catch (x) { out += "|c" + x; }
"#;

/// A generator body (declined to the VM: its body parks and resumes through
/// VM continuation state) throwing out of its finally crosses back into the
/// compiling frame's catch. The finally still runs exactly once.
const GENERATOR_CROSS_SRC: &str = r#"
var fcount = 0;
function* g() { try { yield 1; throw "g"; } finally { fcount++; } }
var it = g();
var out = "" + it.next().value;
try { it.next(); } catch (e) { out += "|" + e; }
out += "|" + it.next().done + "|" + fcount;
"#;

/// The thrown OBJECT survives the park with its identity (not a re-rendered
/// error string), so `e === err` inside the native catch.
const PARKED_IDENTITY_SRC: &str = r#"
var err = { code: 42 };
var o = {};
Object.defineProperty(o, "p", { get: function () { throw err; } });
var out = "";
try { o.p; } catch (e) { out = (e === err) ? "same" : "diff"; }
"#;

/// An exception thrown by a callee Tier-1 *declines* (direct eval forces the
/// decline) crosses back into the compiling frame's catch with its identity.
/// The boundary is native → VM, the other direction of the native → native
/// case above.
const VM_CALLEE_THROW_SRC: &str = r#"
var out = "";
function vmThrow(a) { eval("0"); var all = arguments; if (all.length > 0) { throw { m: 9 }; } return 0; }
try { vmThrow(1); } catch (e) { out = "c" + e.m; }
"#;

#[test]
fn tier1_finally_runs_once_on_every_completion_kind() {
    assert_out_exact(FINALLY_ONCE_SRC, "finally-once");
    assert_all_compiled(FINALLY_ONCE_SRC, "finally-once");
}

#[test]
fn tier1_optional_catch_binding_is_exact() {
    assert_out_exact(OPTIONAL_CATCH_SRC, "optional-catch");
    assert_all_compiled(OPTIONAL_CATCH_SRC, "optional-catch");
}

#[test]
fn tier1_every_thrown_value_reaches_the_catch() {
    assert_out_exact(THROW_VALUES_SRC, "throw-values");
    assert_all_compiled(THROW_VALUES_SRC, "throw-values");
}

#[test]
fn tier1_finally_with_nested_try_is_exact() {
    assert_out_exact(FINALLY_NESTED_TRY_SRC, "finally-nested-try");
    assert_all_compiled(FINALLY_NESTED_TRY_SRC, "finally-nested-try");
}

#[test]
fn tier1_labeled_break_and_continue_run_the_finally() {
    assert_out_exact(LABELED_FINALLY_SRC, "labeled-finally");
    assert_all_compiled(LABELED_FINALLY_SRC, "labeled-finally");
}

#[test]
fn tier1_exception_crosses_two_native_frames_with_finallys() {
    assert_out_exact(CROSS_FRAME_FINALLY_SRC, "cross-frame-finally");
    assert_all_compiled(CROSS_FRAME_FINALLY_SRC, "cross-frame-finally");
}

#[test]
fn tier1_for_of_return_closes_iterator_then_runs_finally() {
    assert_out_exact(FOR_OF_RETURN_SRC, "for-of-return");
    assert_all_compiled(FOR_OF_RETURN_SRC, "for-of-return");
}

#[test]
fn tier1_switch_break_and_continue_run_the_finally() {
    assert_out_exact(SWITCH_BREAK_SRC, "switch-break");
    assert_all_compiled(SWITCH_BREAK_SRC, "switch-break");
}

#[test]
fn tier1_callback_exception_is_caught_natively() {
    assert_out_exact(CALLBACK_THROW_SRC, "callback-throw");
    assert_all_compiled(CALLBACK_THROW_SRC, "callback-throw");
}

#[test]
fn tier1_five_nested_finallys_run_inner_to_outer_once() {
    assert_out_exact(DEEP_FINALLY_SRC, "deep-finally");
    assert_all_compiled(DEEP_FINALLY_SRC, "deep-finally");
}

#[test]
fn tier1_parked_getter_runs_exactly_once() {
    assert_out_exact(PARKED_GETTER_ONCE_SRC, "parked-getter-once");
    assert_all_compiled(PARKED_GETTER_ONCE_SRC, "parked-getter-once");
}

#[test]
fn tier1_parked_value_of_runs_exactly_once() {
    assert_out_exact(PARKED_VALUEOF_ONCE_SRC, "parked-valueof-once");
    assert_all_compiled(PARKED_VALUEOF_ONCE_SRC, "parked-valueof-once");
}

#[test]
fn tier1_parked_proxy_trap_runs_exactly_once() {
    assert_out_exact(PARKED_PROXY_THROW_SRC, "parked-proxy-once");
    assert_all_compiled(PARKED_PROXY_THROW_SRC, "parked-proxy-once");
}

#[test]
fn tier1_rethrow_after_finally_replaces_the_value() {
    assert_out_exact(RETHROW_AFTER_FINALLY_SRC, "rethrow-after-finally");
    assert_all_compiled(RETHROW_AFTER_FINALLY_SRC, "rethrow-after-finally");
}

#[test]
fn tier1_generator_throw_crosses_back_into_the_native_catch() {
    // The generator body is declined by design (it parks and resumes through
    // VM continuation state), so only the compiling entry function is
    // required to run natively.
    assert_out_exact(GENERATOR_CROSS_SRC, "generator-cross");
    assert_entry_compiled(GENERATOR_CROSS_SRC, "generator-cross");
}

#[test]
fn tier1_parked_throw_preserves_object_identity() {
    assert_out_exact(PARKED_IDENTITY_SRC, "parked-identity");
    assert_all_compiled(PARKED_IDENTITY_SRC, "parked-identity");
}

#[test]
fn tier1_exception_from_a_vm_callee_is_caught_natively() {
    // `vmThrow` is declined because it contains direct eval, so
    // only the compiling entry function is required to run natively.
    assert_out_exact(VM_CALLEE_THROW_SRC, "vm-callee-throw");
    assert_entry_compiled(VM_CALLEE_THROW_SRC, "vm-callee-throw");
    // The decline really is the callee's, not a whole-program fallback.
    let unit = CompiledUnit::compile(&module_of(VM_CALLEE_THROW_SRC)).expect("compile");
    let s = unit.stats();
    assert_eq!(s.functions_declined, 1, "expected exactly the direct-eval callee to be declined");
}

/// An exception-heavy microbenchmark: a guarded region whose catch fires on
/// a third of the iterations, with a finally on every one.
const EXC_BENCH_SRC: &str = r#"
function f(n) {
  var s = 0;
  for (var i = 0; i < n; i++) {
    try { if (i % 3 === 0) { throw i; } s += 1; } catch (e) { s += e; } finally { s += 0; }
  }
  return s;
}
var out = f(20000);
"#;

#[test]
fn tier1_bench_exceptions() {
    bench("exceptions", EXC_BENCH_SRC, 1);
}

/// The same program with the throw removed: the guarded region alone (a
/// `try` that never fires) must cost essentially nothing extra.
const EXC_BENCH_NOTHROW_SRC: &str = r#"
function f(n) {
  var s = 0;
  for (var i = 0; i < n; i++) {
    try { s += 1; } catch (e) { s += e; } finally { s += 0; }
  }
  return s;
}
var out = f(20000);
"#;

#[test]
fn tier1_bench_exceptions_no_throw() {
    bench("exceptions-nothrow", EXC_BENCH_NOTHROW_SRC, 1);
}

#[test]
fn dbg_compile_stats() {
    for (name, src) in [
        ("cross", CROSS_FRAME_SRC),
        ("recursive", RECURSIVE_RETHROW_SRC),
        ("parked", PARKED_THROW_SRC),
        ("guarded", GUARDED_LOOP_SRC),
    ] {
        let unit = CompiledUnit::compile(&module_of(src)).expect("compile");
        let s = unit.stats();
        eprintln!("DBG {name}: compiled={} declined={}", s.functions_compiled, s.functions_declined);
    }
}

// ---------------------------------------------------------------------------
// Guarded direct native lexical reads (GetEnvStrict / GetEnv)
// ---------------------------------------------------------------------------

/// The native direct-hit counter triple plus the VM's own ordinary lexical
/// cache, differenced around one Tier-1 run.
type LexDeltas = ((u64, u64, u64), (u64, u64, u64));

/// Tier 1 through the driver's own program path, capturing an uncaught
/// exception instead of panicking.
fn tier1_program_outcome(src: &str) -> Result<Value, String> {
    let m = module_of(src);
    let mut unit = CompiledUnit::compile(&m).expect("Tier-1 compile");
    let mut vm = Interpreter::new();
    unit.run_program(&mut vm)
}

/// Run a program both ways, assert the outcomes are identical (same value,
/// or the same uncaught error), and report the (native direct, VM memo)
/// counter deltas. The whole `read` binding is compared through the global
/// environment, exactly as the rest of this suite does.
fn lex_parity(src: &str, label: &str) -> LexDeltas {
    let _serial = PARITY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    lex_parity_locked(src, label)
}

/// Same as [`lex_parity`], for callers that already hold [`PARITY_LOCK`].
/// Taking it twice deadlocks the suite (the mutex is not reentrant), so the
/// whole-program tests lock once and use this form.
fn lex_parity_locked(src: &str, label: &str) -> LexDeltas {
    let vm_r = vm_outcome(src);
    let t1_r = tier1_program_outcome(src);
    match (&vm_r, &t1_r) {
        (Ok(a), Ok(b)) => assert_eq!(show(a), show(b), "{label}: VM and Tier-1 disagree"),
        (Err(a), Err(b)) => assert_eq!(a, b, "{label}: uncaught errors differ"),
        (a, b) => panic!("{label}: one path threw and the other did not: {a:?} vs {b:?}"),
    }
    let m = module_of(src);
    let mut unit = CompiledUnit::compile(&m).expect("Tier-1 compile");
    let mut vm = Interpreter::new();
    let nb = jx_ir::backend::baseline::native_lexical_counts();
    let lb = jx_ir::backend::baseline::lexical_counts();
    let _ = unit.run_program(&mut vm);
    let na = jx_ir::backend::baseline::native_lexical_counts();
    let la = jx_ir::backend::baseline::lexical_counts();
    (
        (na.0 - nb.0, na.1 - nb.1, na.2 - nb.2),
        (la.0 - lb.0, la.1 - lb.1, la.2 - lb.2),
    )
}

/// Every program here is a plain lexical read the guarded native lane must
/// answer directly, and the VM and Tier-1 answers must be identical.
const LEXICAL_DIRECT_CASES: &[(&str, &str, i32, u64)] = &[
    (
        "global-let",
        r#"
let g = 1;
function read() { return g; }
var out = 0;
for (var i = 0; i < 100; i++) { g = i; out += read(); }
"#,
        4950,
        99,
    ),
    (
        "global-var-mutable",
        r#"
var g = 1;
function read() { return g; }
var out = 0;
for (var i = 0; i < 100; i++) { g = i; out += read(); }
"#,
        4950,
        99,
    ),
    (
        "captured-let",
        r#"
let total = 0;
function outer(seed) {
  let captured = seed;
  function middle() {
    let step = 1;
    function inner() { let sum = 0; for (let j = 0; j < 50; j++) sum += captured + step; return sum; }
    return inner();
  }
  return middle();
}
for (let i = 0; i < 100; i++) total += outer(i);
var out = total;
"#,
        252500,
        4988,
    ),
    (
        "closure-env",
        r#"
function mk() { let s = 1; return function () { return s; }; }
var f = mk();
var out = 0;
for (var i = 0; i < 100; i++) out += f();
"#,
        100,
        99,
    ),
    (
        "parameter-env",
        r#"
function pair(a, b) {
  function reader() { return a * 10 + b; }
  let s = 0;
  for (let i = 0; i < 100; i++) s += reader();
  return s;
}
var out = pair(2, 3);
"#,
        2300,
        198,
    ),
    (
        "three-scopes",
        r#"
function f() {
  let a = 1;
  {
    let b = 2;
    {
      let c = 3;
      function r() { return a + b + c; }
      var out = 0;
      for (var i = 0; i < 100; i++) out += r();
      return out;
    }
  }
}
var out = f();
"#,
        600,
        297,
    ),
    (
        "shadowed-param",
        r#"
var g = 1;
function f(g) { return function () { return g; }; }
var a = f(4), b = f(7);
var out = a() * 10 + b();
"#,
        47,
        1,
    ),
    (
        "string-binding",
        r#"
function f() {
  let s = "abc";
  let t = s + "d";
  function r() { return s + "|" + t; }
  return r().length;
}
var out = 0;
for (var i = 0; i < 100; i++) out += f();
"#,
        800,
        99,
    ),
];

#[test]
fn tier1_native_direct_lexical_reads_are_exact() {
    // The counters are process-global: hold the parity lock for the whole
    // test, so a concurrent test's Tier-1 run cannot land inside this one's
    // counter window.
    let _serial = PARITY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (label, src, expected, min_native) in LEXICAL_DIRECT_CASES {
        let ((native, strict, ordinary), (_, memo_hits, _)) = lex_parity_locked(src, label);
        assert_eq!(
            read_global(&vm_program(src).1, "out").as_ref().map(show),
            Some((*expected).to_string()),
            "{label}: unexpected VM answer"
        );
        assert!(
            native >= *min_native,
            "{label}: the guarded native direct read never fired \
             (native={native}, expected at least {min_native})"
        );
        assert!(
            strict + ordinary == native,
            "{label}: native direct hits split across strict/ordinary does not add up"
        );
        // The native direct-hit family is separate from the VM's own
        // ordinary lexical cache: on a loop-heavy program only the first
        // execution per site reaches the memo, so the memo count stays far
        // below the direct one.
        assert!(
            *min_native < 2 || memo_hits * 4 <= native,
            "{label}: the VM's lexical cache absorbed the reads \
             (native={native}, memo={memo_hits})"
        );
    }
}

/// Programs whose reads must NOT be answered by the direct lane: they all
/// fall back to the exact VM handler, whose answer is byte-identical.
const LEXICAL_FALLBACK_CASES: &[(&str, &str)] = &[
    (
        "tdz-let",
        r#"var out = 0; try { let x = x; } catch (e) { out = e instanceof ReferenceError ? 1 : 2; }"#,
    ),
    (
        "tdz-const",
        r#"var out = 0; try { const c = c; } catch (e) { out = e instanceof ReferenceError ? 1 : 2; }"#,
    ),
    (
        "tdz-message",
        r#"var out = 0; let a = 1; { let b = a + b; } out = 1;"#,
    ),
    (
        "const-write",
        r#"var out = 0; const x = 7; try { x = 2; } catch (e) { out = e instanceof TypeError ? x : 9; }"#,
    ),
    (
        "with-scope",
        r#"var x = 1; function f(o) { with (o) { return x; } } var out = f({x: 4}) * 10 + f({});"#,
    ),
    (
        "with-shadow-write",
        r#"var out = 0; function f(o) { with (o) { return x + y; } } var out2 = 0; out = f({x: 4, y: 5});"#,
    ),
    (
        "eval-injected-binding",
        r#"var x = 2; function f() { function read() { return x; } var a = read(); eval('var x = 9'); return a * 10 + read(); } var out = f();"#,
    ),
    (
        "direct-eval-scope",
        r#"var out = 0; function f() { let v = 1; eval('v = 5'); return v; } out = f();"#,
    ),
    (
        "catch-param",
        r#"var out = 0; try { throw 5; } catch (e) { out = e; }"#,
    ),
    (
        "catch-param-shadows",
        r#"var e = 1; var out = 0; try { throw 5; } catch (e) { out = e; } out = out * 10 + e;"#,
    ),
    (
        "class-heritage-env",
        r#"class A { greet() { return 1; } } class B extends A {} var out = new B().greet();"#,
    ),
    (
        "class-field-read",
        r#"class C { constructor() { this.v = 3; } read() { return this.v; } } var out = new C().read();"#,
    ),
    (
        "nested-let-write",
        r#"function f() { let n = 0; for (let k = 0; k < 400; k++) { n = n + k; } return n; } var out = f();"#,
    ),
    (
        "var-hoisting",
        r#"function f() { return g; var g = 4; } var out = f();"#,
    ),
];

#[test]
fn tier1_lexical_fallbacks_are_exact_and_uncounted() {
    let _serial = PARITY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (label, src) in LEXICAL_FALLBACK_CASES {
        let ((native, _, _), _) = lex_parity_locked(src, label);
        assert_eq!(
            native, 0,
            "{label}: a read that must fall back to the VM was answered \
             by the native direct lane (native={native})"
        );
    }
}

/// The TDZ ReferenceError the VM raises must be the one Tier-1 produces:
/// same class, same message, on the uncaught path as well as inside a
/// `try` that observes it.
#[test]
fn tier1_lexical_tdz_reference_error_is_exact() {
    for (label, src) in [
        (
            "tdz-uncaught-let",
            r#"var out = 0; let a = 1; { let b = a + b; } out = 1;"#,
        ),
        (
            "tdz-closure",
            r#"var out = 0; function f() { return b; let b = 1; } try { out = f(); } catch (e) { out = e instanceof ReferenceError ? 1 : 2; }"#,
        ),
        (
            "tdz-block-scope",
            r#"var out = 0; { let y = y; } out = 1;"#,
        ),
        (
            "tdz-loop-body",
            r#"var out = 0; for (let i = 0; i < 3; i++) { let z = z; out += 1; } out = out;"#,
        ),
        (
            "tdz-const",
            r#"var out = 0; try { const c = c; } catch (e) { out = e instanceof ReferenceError ? 1 : 2; }"#,
        ),
    ] {
        lex_parity(src, label);
    }
}

/// Mutable bindings: reads and writes both go through the correct path, and
/// a `let`/`var` written between two reads is observed by the second one.
#[test]
fn tier1_lexical_mutable_bindings_are_exact() {
    for (label, src) in [
        (
            "let-write-then-read",
            r#"function f() { let n = 0; n = n + 1; function r() { return n; } n = 41; return r() + 1; } var out = f();"#,
        ),
        (
            "var-write-then-read",
            r#"function f() { var n = 0; n = n + 1; function r() { return n; } n = 41; return r() + 1; } var out = f();"#,
        ),
        (
            "let-captured-twice",
            r#"function f() { let n = 1; function inc() { n = n + 1; } function get() { return n; } inc(); inc(); return get(); } var out = f();"#,
        ),
        (
            "var-captured-twice",
            r#"function f() { var n = 1; function inc() { n = n + 1; } function get() { return n; } inc(); inc(); return get(); } var out = f();"#,
        ),
        (
            "let-in-loop-per-iteration",
            r#"var out = 0; for (let i = 0; i < 50; i++) { let k = i; out += k; } out = out;"#,
        ),
        (
            "closure-per-iteration",
            r#"var fns = []; for (let i = 0; i < 20; i++) { fns.push(function () { return i; }); } var out = 0; for (var i = 0; i < 20; i++) out += fns[i]();"#,
        ),
    ] {
        lex_parity(src, label);
    }
}

/// A moving collector must never stale a value the native code holds: the
/// value is a register of a live frame, which is the collector's own root
/// set, and the learned entry caches no reference and no value.
#[test]
fn tier1_native_direct_lexical_reads_survive_moving_gc() {
    // One lock for the whole test, and `lex_parity_locked` (not
    // `lex_parity`, which would take it a second time and deadlock).
    let _serial = PARITY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let src = r#"
let total = 0;
function outer(seed) {
  let captured = seed;
  let churn = { a: seed, b: seed + 1, c: [seed, seed + 2] };
  function middle() {
    let step = 1;
    function inner() {
      let sum = 0;
      for (let j = 0; j < 120; j++) {
        sum += captured + step + churn.a + churn.c[0];
        if (j % 7 === 0) churn = { a: j, b: j + 1, c: [j, j + 2] };
      }
      return sum;
    }
    return inner();
  }
  return middle();
}
for (let i = 0; i < 600; i++) total += outer(i);
function strings(seed) {
  let s = "seed" + seed;
  let t = s + "-tail";
  function reader() { return s + "|" + t; }
  return reader().length;
}
for (let i = 0; i < 300; i++) total += strings(i);
for (let i = 0; i < 300; i++) { let k = i; const r = function () { return k; }; total += r(); }
var out = total;
"#;
    let ((native, _, _), _) = lex_parity_locked(src, "moving-gc");
    assert!(native >= 100, "moving-gc: no native direct reads happened");
    let (vm_outcome, _) = vm_program(src);
    let (t1_outcome, _, _) = tier1_program(src);
    assert_eq!(show(&vm_outcome), show(&t1_outcome));
}

/// The default build is Tier-1-off: the same program must produce the same
/// answer whether or not the guarded lane exists, and the lane is disabled
/// by `JX_BL_LEXICAL=0`.
#[test]
fn tier1_native_direct_lexical_reads_default_off_is_identical() {
    // Runs Tier-1 without reading any counter, but hold the lock anyway so a
    // concurrently-running parity test's counter window stays clean.
    let _serial = PARITY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let src = r#"
let g = 1;
function read() { return g; }
var out = 0;
for (var i = 0; i < 100; i++) { g = i; out += read(); }
"#;
    let (a, _) = vm_program(src);
    let (b, _, _) = tier1_program(src);
    assert_eq!(show(&a), show(&b));
    let b2 = jx_ir::backend::baseline::is_enabled();
    assert!(!b2, "Tier-1 must be off by default");
}

/// Opt-in diagnostic. Run alone with JX_BL_PROFILE_HELPERS=1 and --nocapture.
/// Timings are inclusive sampled wall time and may overlap across categories.
#[test]
#[ignore = "opt-in helper timing diagnostic"]
fn tier1_richards_helper_samples() {
    assert!(std::env::var_os("JX_BL_PROFILE_HELPERS").is_some());
    let src = include_str!("../bench/richards.js")
        .replace("var COUNT = 2500000;", "var COUNT = 5000;");
    let module = module_of(&src);
    let mut unit = CompiledUnit::compile(&module).expect("compile Richards");
    let mut vm = Interpreter::new();
    let start = Instant::now();
    unit.run_program(&mut vm).expect("run Richards");
    let stats = unit.stats();
    eprintln!("Richards 5K elapsed={:?} stats={:?}", start.elapsed(), stats);
    for (name, (samples, nanos)) in ["call", "operation", "property-load", "property-store", "lexical"].iter()
        .zip(baseline::helper_time_samples()) {
        eprintln!("{name}: samples={samples} inclusive_sample_ns={nanos}");
    }
    let names = ["call", "operation", "property-load", "property-store", "lexical",
        "method-resolution", "call-preparation", "arguments", "value-copy",
        "frame-sync", "guest-execution"];
    for (name, (samples, inclusive, exclusive)) in names.iter().zip(baseline::helper_time_details()) {
        eprintln!("{name}: samples={samples} inclusive_ns={inclusive} exclusive_ns={exclusive}");
        assert!(exclusive <= inclusive);
    }
    assert!(stats.native_calls > 0);
    assert!(baseline::helper_time_samples().iter().any(|(n, _)| *n > 0));
}
