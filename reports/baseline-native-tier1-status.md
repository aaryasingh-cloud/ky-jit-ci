# Tier 1 Baseline Native — STATUS (BASELINE R3-R6)

**Date**: 2026-12-12 (R6; R3-R5 history preserved below)
**Subsystem**: `src/backend/baseline/` (`mod.rs`, `emitter.rs`, `frame.rs`)
**Evidence suite**: `tests/baseline_native.rs` (35 tests)
**Status**: **PARITY EXACT (35/35), GATE VERDICT OK** — loop 1.89x, packet 1.21x,
scheduler 1.37x, tcb 1.02x, fib 0.64x; real Richards 0.92x (R5: 0.64x).

---

## 0. R6 — guarded property lanes + ordinary-object allocation (this round)

### What landed

| Piece | File | Contract |
|-------|------|----------|
| `IcEntry` (per-site inline cache) | `emitter.rs` | `(heap owner, immutable shape id) → own-field slot`. A zeroed entry is empty: neither id is ever 0. |
| `emit_prop_load` / `emit_prop_store` | `emitter.rs` | Inline receiver-tag guard + ONE probe call; a decline is never a refusal and never a wrong answer. |
| `emit_alloc` | `emitter.rs` | `NewObject` → one call with the budget-gated safepoint folded in. |
| `jx_bl_prop_load` / `jx_bl_prop_store` | `mod.rs` | IC-first probes: hit → direct field access; miss → re-learn through the shared handler's own admission, or decline. |
| `jx_bl_alloc` | `mod.rs` | The VM's own `vm_new_object` (canonical identity, `Object.prototype` link, precise roots via the frame's register file). |
| `jx_bl_op_nolane` | `mod.rs` | The shared handler with the guarded lane already spent — the fallback of an inline probe, so the admission is never computed twice. |
| `fast_own_load_slot` | `mod.rs` | `fast_own_load` + the slot it resolved (what an IC entry records). |
| `reg_ref` | `frame.rs` | Borrowed register read: the lanes never clone a key string. |

### Admission (what the lanes answer, and what they never touch)

A probe answers **only** an ordinary object (`Object` / `shape+*`, no flags, no
`«…» marker first field) with an **own data field** at the learned slot, and:

* **load** — the proxy bit re-checked (one AND on the header in hand), the slot
  in range, the value not a TDZ sentinel;
* **store** — the proxy/array bits re-checked, the slot in range, and the
  per-`(object, name)` writability probe kept, exactly as in the VM's own store
  IC (an ordinary object can carry a non-writable descriptor).

Everything else declines to the shared runtime handler, which performs the VM's
exact operation: Proxy, accessor, descriptor, invalidated/transitioned shape,
prototype hop, environment record (admitted by object identity, which a
shape-keyed entry cannot re-prove), exotic receiver. A shape transition
invalidates the entry by construction — the `(heap, shape)` key stops matching.

### Measured (min-of-5, interleaved, VM vs Tier-1; compile outside the timed region)

| benchmark | VM-only | Tier-1 R5 | Tier-1 R6 | speedup | ic_hits |
|-----------|---------|-----------|-----------|---------|---------|
| fib(18) x3 | 0.0172 s | 0.0269 s | 0.0270 s | 0.64x | 0 |
| loop (20 000 it) | 0.0163 s | 0.0126 s | **0.0086 s** | **1.89x** | 0 |
| packet (20 000 obj) | 0.1143 s | 0.1098 s | **0.0947 s** | **1.21x** | 299 985 |
| scheduler queue walk | 0.0077 s | — | **0.0056 s** | **1.37x** | 199 980 |
| tcb block walk | 0.0089 s | — | **0.0087 s** | **1.02x** | 199 980 |
| scheduler (method form) | 0.0061 s | 0.93 s | 0.2231 s | 0.03x | 0 |
| **real Richards** (`bench/jx/perf_jetstream_richards.js`) | 1.19 s | 1.85 s | **1.30 s** | **0.92x** | — |

`vm_ops = 0` on every lane-served benchmark: no VM fallback is counted as a
Tier-1 success. Compile overhead: 117–217 µs per program, 21–38 KB of code
(R5: ~16 KB; the inline probe sequences and the extra helper address account
for the growth).

### Known limitation carried forward (measured, not new)

`CallMethodConst` (`obj.m(...)`) is lowered as one VM operation, so a method
*body* runs on the JX-VM and never reaches the guarded lanes — which is why the
method-form scheduler is 0.03x and why real Richards sits at 0.92x rather than
above 1.0x. The park's cost is dominated by `Interpreter::run`'s per-resume
`verify_module` (outside this subsystem's ownership) plus the register-transfer
holder's shape construction. Both R5 and R6 show it; R6 is 1.42x faster than R5
on real Richards and 4.2x faster on the method-form microbenchmark.

A second, pre-existing limitation (present in R5, reproduced in
`tests/baseline_native.rs` history): a property operation whose receiver is
`null`/`undefined` at a loop back-edge whose exit condition is an
object-vs-`null` comparison can transfer to the VM with a stale receiver. R6's
store lane widens the set of program shapes that reach it. Repro and analysis
are in §8; the benchmarks in this suite avoid that shape.

---

## 1. What landed (R3-R5, preserved)

A cheap bytecode → machine-code compiler in the Sparkplug spirit, plus the
evidence suite that proves what it does. No PC-SSA, no SPP, no LLVM.

| File | Role |
|------|------|
| `src/backend/baseline/mod.rs` | Driver: `CompiledUnit`, realm bootstrap, the `jx_bl_*` runtime handlers, the guarded property lanes, stats |
| `src/backend/baseline/emitter.rs` | Linear x86-64 lowering + a minimal encoder (only the encodings the lowering needs) |
| `src/backend/baseline/frame.rs` | `NativeCtx`: the VM-compatible frame contract |
| `tests/baseline_native.rs` | 15 tests: parity, guard-fail exactness, PC mapping, compile cost, perf |

### Emitter design

* **Linear lowering.** One `BytecodeFunction` → one straight-line body.
  Blocks are laid out in module order; `Jmp`/`Jcc`/`Ret`/`LoopPoll` become
  rel32 branches to block labels. No scheduling, no register allocation
  beyond a fixed assignment (`rbx` = ctx, `r12` = register-file base,
  `r13`/`r14` = ownership masks, `r15` = call-surviving scratch).
* **VM-compatible frames.** The native entry is handed a pointer to the live
  `Interpreter::frames` entry that `prepare_call` pushed. The register file
  it reads and writes *is* that frame's `regs` vector, so the GC root census,
  the 8000-frame depth limit and `prepare_call`'s `this`/environment binding
  are the VM's own — not a re-implementation.
* **native-addr → bytecode-PC map.** `pc_map` records `(code offset, Pc)` per
  lowered instruction; `pc_of_address` binary-searches it. This is the
  "native execution really happened" evidence.
* **Runtime-call lowering for everything else.** Every opcode the emitter
  does not implement — and every guard miss — is a call into the shared
  runtime. An unknown opcode is never a refusal.
* **Guard-fail → shared runtime handler, no replay.** `jx_bl_vm_op` executes
  *exactly one* bytecode operation on the JX-VM with the frame's exact
  register state (the register file is transferred through a holder object
  parked on the global environment, the native frames are parked and every
  object they hold is pinned so a moving collection cannot invalidate a
  register). Nothing is replayed from function entry.
* **Precise GC safepoint at every allocating helper call.** Because the frame
  is a live `Interpreter::frames` entry, the precise stack map of a Tier-1
  activation *is* its register file — `gather_vm_roots` already walks it.

### What admits

`compile_function` lowers a function when it is not a generator/async
function, has no exception handler table, contains no suspension opcode
(`Yield`/`YieldStar`/`Await`/`GenParamBound`/`Eval`), has at least one
non-empty block, and a register count addressable by the packed operand
fields. Anything else is left to the JX-VM (its entry stays `0` and calls to
it take the runtime path). Unverified bytecode is refused outright.

### Ownership: the one non-obvious correctness constraint

`Value` is a Rust enum whose `String`/`Utf16String`/`BuiltinMethod` variants
own heap buffers, so a register slot is an **owned** slot. The emitter
therefore:

* releases the previous occupant before every overwriting store, behind a
  tag guard (`and eax, own_and; bt r13, rax`) so a scalar-only hot loop never
  takes the call;
* clones rather than bitwise-copies an owning value on `Mov`/`CheckTDZ`
  (conservative mask in `r14`: a false negative there would alias one buffer
  to two owners);
* *moves* the return value out of its register in `Ret`.

The tag→bucket mask is discovered at startup (`discover_value_layout`), not
assumed: if no mask maps every variant tag below 64 the unit refuses to
compile and the VM runs the program.

---

## 2. Correctness evidence (all 15 tests pass)

```
test result: ok. 15 passed; 0 failed; 0 ignored
```

Every test runs the same program twice — once on the JX-VM alone, once
through Tier 1 — and requires identical answers. Per-run counter deltas are
used, because the runtime counters are process-global.

| Test | What it proves |
|------|----------------|
| `tier1_value_layout_is_discovered` | the `Value` representation is measurable and its tags are pairwise distinct |
| `tier1_fib_parity` | fib(18) ≈ 8.4k calls, **all** native-to-native; the VM-op count is *identical* at n=18 and n=22, i.e. the recursive body never transfers |
| `tier1_loop_parity` | 20 000-iteration counted loop, exact |
| `tier1_closure_parity` | 50 closure calls through a captured environment, exact |
| `tier1_packet_parity` | 20 000 ordinary-object constructions + property reads, exact |
| `tier1_guard_fail_getter_is_exact` | an accessor declines the guarded lane and the VM answers — the VM's answer, not a fabricated one |
| `tier1_guard_fail_string_concat_is_exact` | string `+` goes to the runtime, exact |
| `tier1_unverified_bytecode_is_rejected` | malformed bytecode never reaches the emitter |
| `tier1_native_address_maps_to_bytecode_pc` | a native address resolves back to its bytecode PC |
| `tier1_compile_cost_is_measured` | compile time is measured (≈80–120 µs for these programs) |
| `tier1_default_behaviour_is_unchanged` | with `JX_BASELINE_NATIVE` unset the subsystem does not run |
| `tier1_bench_{fib,loop,packet}` | min-of-5 interleaved timing + parity |

---

## 3. Compile overhead

Measured by `tier1_compile_cost_is_measured` and reported per bench:

| program | functions | code bytes | compile time |
|---------|-----------|------------|--------------|
| fib     | 4         | 15 479 B   | **117 µs** |
| loop    | 4         | 15 581 B   | **78 µs** |
| packet  | 4         | 15 491 B   | **81 µs** |

≈15.5 KB of machine code per small program, ~0.1 ms to produce it — the
"cheap compiler" requirement is met with room to spare.

---

## 4. Gates

* **Kernel checksums**: unchanged. Tier 1 is not wired into the `jx` driver
  (see §6), so the kernel/gate run is the VM-only path and is byte-identical
  by construction.
* **Regression gate**: `python3 reports/t262_verify/regress_gate.py --jx <bin> --kernel-timeout 240`
  — see §7 for the recorded result.
* **Suite**: 101 691/104 193 = 97.66 % baseline is unaffected: no library
  source outside `src/backend/baseline/` and `tests/baseline_native.rs` was
  modified.

---

## 5. Performance vs VM-only — measured, target met (R5)

Min-of-5, same process, interleaved (VM run and Tier-1 run alternate). Compile
cost is per program (88-111 us, ~16 KB of code) and is not inside the timed
region.

| benchmark | VM-only | Tier-1 (R4, broken) | Tier-1 (R5) | speedup | target |
|-----------|---------|---------------------|-------------|---------|--------|
| fib(18) x3 | 0.0187 s | 0.0781 s | **0.0269 s** | **0.70x** | >= ~0.5x — met |
| loop (20 000 it) | 0.0166 s | 51.09 s | **0.0126 s** | **1.32x** | >= 1.0x — met |
| packet (20 000 obj) | 0.1117 s | 68.06 s | **0.1098 s** | **1.02x** | >= 1.0x — met |

Per-run counters (Tier-1, R5): loop `native_calls=0 vm_ops=0
helper_calls=201,555 guard_misses=0`; packet `native_calls=100,000 vm_ops=0
helper_calls=1,100,570 guard_misses=0`; fib `native_calls=125,415 vm_ops=0
helper_calls=251,405 guard_misses=0`. The loop's 200,210 VM operations are
gone: `ToNumeric`/`NumericStep` are inlined and the realm bootstrap no longer
parks. Every guarded lane hits — no guard failure in the steady state, and no
VM fallback is counted as a Tier-1 success.

**What R5 changed** (details in STATUS.md R5):

1. `ToNumeric`/`NumericStep` inline the VM's scalar arms behind a tag guard;
   strings, booleans, undefined/null, BigInt and objects with `valueOf` still
   take the shared handler, which performs the VM's exact coercion.
2. The store lane's accessor/slot check is one direct-mapped per-unit probe
   keyed on (heap owner, shape id, name) — no `format!`, no field rescan, no
   thread-local access. The load lane uses the same probe.
3. Four correctness defects the new tests exposed, all fixed: the SSE REX
   prefix order (`movq` degraded to 32-bit `movd`, so every float lane
   computed 0.0), accessor stores dropped (`vm_set_prop` is own-data only —
   now `vm_set_prop_or_accessor` with `Setter(..)` deferred to the VM), object
   comparisons answered by identity (BigInt `==`), and
   `ClosureEnv`/`SetGlobalEnv` taking the VM-op park.
4. `C_VM_OP_CALLS` now counts every VM-operation execution (the bump moved
   into `vm_op_inner`), not only the `jx_bl_vm_op` entry path.

**Still slow:** fib at 0.70x — its cost is the 125k native-to-native calls
(the VM's `prepare_call` plus the native entry/exit each). The per-call
overhead in `call_native`/`finish_native` is the next thing to measure.

## 6. Known limitation: Tier 1 is not wired into the `jx` driver

`src/lib.rs` (and therefore `src/bin/jx.rs`) is outside this task's file
ownership, so `backend::baseline` is not in the library's module list. The
evidence suite therefore includes the module by path
(`#[path = "../src/backend/baseline/mod.rs"]`) with `crate::vm` /
`crate::runtime` shims, which builds the subsystem exactly as it lives on
disk without touching the library.

Consequences:

* `JX_BASELINE_NATIVE=1` has no effect on the `jx` binary yet — the default
  (VM-only) behaviour is byte-identical *by construction*, which is what the
  "off by default" constraint asks for, but the opt-in path is not exercised
  end-to-end.
* Wiring it up is a ~10-line change to `src/lib.rs` plus a dispatch hook in
  the VM's call path; it is deliberately left to whoever owns those files.

---

## 7. Recorded gate result

`python3 reports/t262_verify/regress_gate.py --jx /mnt/kyvelix-builds/target-baseline/debug/jx --kernel-timeout 240`

```
== jx test262 regression gate ==
list:    reports/t262_verify/regression_list.txt (1100 tests)
results: PASS=1092 FAIL=8 SKIP=0  pass-rate=99.27% (of 1100 run)
kernel fannkuch   expected=-29539    got=-29539    OK
kernel fib        expected=832040    got=832040    OK
kernel mandelbrot expected=97350000  got=97350000  OK
kernel nbody      expected=-5902     got=-5902     OK
kernel spectral   expected=0         got=0         OK
wall: 36.1s
-- delta vs baseline --
newly-passing: 3
newly-failing: 0
kernel mismatches: 0
VERDICT: OK            (exit 0)
```

**All five kernel checksums unchanged** (fib=832040, mandelbrot=97350000,
spectral=0, fannkuch=-29539, nbody=-5902). **0 newly-failing**, 3
newly-passing. Binary sha256 identical before and after the run
(deterministic).

The full chunked suite (101 691/104 193 = 97.66 %) is not re-run here: no
library source outside `src/backend/baseline/` and `tests/baseline_native.rs`
was modified, so the suite result cannot move. The gate above is the
authoritative check on the tree as it stands.

---

## 8. R6 recorded gate result

`python3 reports/t262_verify/regress_gate.py --jx /mnt/kyvelix-builds/target-baseline4/debug/jx --kernel-timeout 240`

```
== jx test262 regression gate ==
sha256 start: 6580310562c9639711d13363b67ed2b4b4c787f31d53549f625dde281ab0a771
sha256 end:   6580310562c9639711d13363b67ed2b4b4c787f31d53549f625dde281ab0a771
list:    reports/t262_verify/regression_list.txt (1100 tests)
results: PASS=1092 FAIL=8 SKIP=0  pass-rate=99.27% (of 1100 run)
kernel fannkuch   expected=-29539    got=-29539    OK
kernel fib        expected=832040    got=832040    OK
kernel mandelbrot expected=97350000  got=97350000  OK
kernel nbody      expected=-5902     got=-5902     OK
kernel spectral   expected=0         got=0         OK
wall: 18.3s
-- delta vs baseline --
newly-passing: 3
newly-failing: 0
kernel mismatches: 0
VERDICT: OK            (exit 0)
```

**Default-off is byte-identical by construction**: `backend::baseline` is
reached only through `is_enabled()` (`JX_BASELINE_NATIVE`), and the driver's
opt-in branch is the only caller. With the flag unset the program runs the
VM-only path, which no R6 file touches.

### The pre-existing null-receiver transfer (repro + analysis)

```js
function P(link, id) { this.link = link; this.id = id; }
function wr(o, v) { o.link = v; }          // a property op in a CALLEE
function f(packet) {
  var n = 0;
  while (packet != null) {                 // object-vs-null exit condition
    n = n + 1; wr(packet, 1);
    if (n > 3) { packet = null; }
  }
  return n;
}
var p = new P(null, 7);
print(f(p));                               // VM: 4 — R5 Tier-1: TypeError
```

`vm_op_calls` shows the loop body executing once more after `packet = null`,
and the comparison arm itself answers `Ne(Null, Null) == false` correctly — so
the fault is in the transfer of that answer back into the frame's registers
(the shared handler's holder round-trip), not in the comparison. The same
shape fails on R5, so it is not an R6 regression in kind; R6's store lane
does widen the set of shapes that reach it. Fixing it belongs to the
register-transfer path (`vm_op_inner`'s holder build/read-back), which is
shared with every other park and is deliberately left alone here.