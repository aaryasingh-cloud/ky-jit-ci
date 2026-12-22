# DOWHILE_BACKEDGE_HANDOFF.md — native do-while miscompile (2026-11-25)

> **RESOLVED 2026-11-26** — fixed by invalidating `self.flags` at the top of
> `emit_gc_poll` in `src/backend/x86_64.rs` (the site that destroys the flags),
> which closes the terminator's opportunistic fusion across every poll, not just
> the back-edge one. A **second, latent defect** surfaced while pinning the fix
> under GC load and is also fixed: `live_before_op` now spills a `Branch`'s
> condition, because the condition is block-local and `visit_op_operands`
> deliberately drops it, so the poll's slow path used to clobber it. Eight
> native-path regression tests added (7 do-while + 1 deterministic
> slow-path latch test). Full diagnosis, before/after evidence and test
> results: **`DOWHILE_BACKEDGE_FIX.md`** (§3.1 covers the second fix).
> The diagnosis below is kept as the original record.

## 1. Summary

**Every `do { ... } while (cond)` loop on the native (x86-64) path executes its
body exactly once.** The conditional back edge is never taken, for every
condition shape. `while` and `for` loops are unaffected.

Root cause is in `src/backend/x86_64.rs` (backend agent's domain): the GC
safepoint poll emitted at a loop back edge clobbers the condition flags that
the block's fused conditional `Branch` terminator reads. The poll is emitted
inline in `emit_blocks` and is **not an `Op`**, so the flag-fusion safety check
(`fused_cmp_for` → `op_keeps_flags`) cannot see it.

Pre-existing: reproduces byte-for-byte on the frozen r13 binary
(`/tmp/jx-262-agents/r13_jx_frozen`). Not a session regression.

This note is a diagnosis + handoff. **No edit was made to
`src/backend/x86_64.rs`** (not my file). My own deliverables
(`src/dynamic/**`, `src/lower/ast_to_ssa.rs`, `src/bin/jx.rs`) are unaffected
and verified green.

## 2. Minimal repro

```js
let n=0; do { n=n+1; } while (n<3); print(n);
```

| engine | output |
|--------|--------|
| jx (native, current binary md5 `d5133ad827fc0701ac35406269bd4424`) | `1` |
| jx (frozen r13) | `1` |
| node v22.23.5 | `3` |

The same program is already an expected-pass integration case:
`tests/final_net.rs:1159` — `("cs_740", "let n=0; do { n=n+1; } while (n<3); print(n);", "3")`
(currently red, pre-existing on r13).

Blast radius — **all** do-while loops, regardless of condition shape (the latch
block always ends in `i32ne(cond, 0)` + `branch`, which always fuses):

| program | jx | node |
|---------|----|------|
| `do { n=n+1; } while (n<3)` | 1 | 3 |
| `do { n=n+1; } while (n != 3)` | 1 | 3 |
| `do { x=x+1.0; } while (x<3.0)` | 1 | 3 |
| `do { n=n+1; b = n<3; } while (b)` | 1 | 3 |
| `do { print(n); n=n+1; } while (n<3); print(n)` | `0 1` | `0 1 2 3` |
| `do { n=n+1; } while (true)` | exits immediately, exit 0 | hangs (correct) |
| `while (i<3) { print(i); i=i+1; }` | `0 1 2` ✓ | `0 1 2` |
| `for (let i=0;i<3;i++) print(i);` | `0 1 2` ✓ | `0 1 2` |

## 3. The SSA IR is correct (lowering ruled out)

`jx --dump-ir` on the repro:

```text
fn <main>()
  block 0:
    const 0
    jump 1 (%0)
  block 1(%0):
    const 1
    checked_i32add %0, %1 trap 0
    jump 2 (%2)
  block 2(%0):
    const 3
    i32lt %0, %1
    const 0
    i32ne %2, %3
    branch %4 then 1 (%0) else 3 (%0)      <-- back edge = then-arm, correct
  block 3(%0):
    Print
    undefined
    return %2
```

`src/lower/ast_to_ssa.rs:6322` (`lower_do_while`) emits exactly this. The
defect is downstream, in code generation. Executing path:
`src/tiers/dispatch.rs:420` `compile_with_tiers` step 1 → `X86Codegen`
(`src/backend/x86_64.rs`); `JX-TIER: compiled`. `src/tiers/t2_pic.rs` Branch
emission (2654–2689) and OSR check (2166–2190) were read and ruled out — the
PIC tier is not the executing path here.

## 4. Root cause: back-edge GC poll clobbers the fused branch's flags

### 4.1 The poll

`src/backend/x86_64.rs`, `emit_blocks` (10709), lines 10764–10771:

```rust
// The loop back-edge poll: emitted just before the terminator, so
// it runs on every traversal of the back edge. ...
if back_edge && oi + 1 == nops && is_terminator(op) {
    let live = self.live_before_op(i, oi);
    self.emit_gc_poll(PollLocation::LoopBackedge, SafepointKind::LoopPoll, &live);
}
self.emit_op(i, oi, op);
```

`back_edge` comes from `self.analysis.back_edge_blocks` (10742). The poll is
**not an `Op`** — it is emitted inline, between the block's last real op and
its terminator.

### 4.2 The fusion

`fused_cmp_for` (10796) lets a `Branch` whose condition is a compare in the
same block branch directly on that compare's flags. Its safety check
(10834–10839) only inspects the **ops** between the compare and the
terminator:

```rust
if ops.as_slice()[oi + 1..last]
    .iter()
    .any(|op| !op_keeps_flags(op))     // op_keeps_flags at 4404
{
    return None;
}
```

The poll is invisible to this check. For a do-while latch the IR is always
`const 0; i32ne %cond, %0; branch %res then <latch> else <exit>`, so the
`i32ne` is the branched-on value, is used exactly once, and has no ops between
it and the terminator — **fusion always applies**, and the terminator emits a
bare `jne` reading the `i32ne`'s flags.

### 4.3 The emitted code (from `/tmp/dw.elf`, `objdump -d`)

Loop body starts at `0x404390`; condition at `0x4043b2`:

```asm
4043b2: cmp    $0x3,%rcx          ; i32lt  (n < 3)
4043b6: setl   %dl
4043b9: movzbq %dl,%rdx
4043bd: cmp    $0x0,%rdx          ; i32ne  (result != 0)  <-- flags the jne needs
4043c1: setne  %dl
4043c4: movzbq %dl,%rdx           ; mov: flags preserved
4043c8: movabs $0x409008,%rax     ; GC poll flag word
4043d2: cmpq  $0x0,(%rax)         ; <-- CLOBBERS the condition flags
4043d6: je     0x404407           ; flag word == 0 -> skip poll stub
4043dc: ...call poll stub...      (only when the GC is marking)
404407: jne    0x4043a2           ; back edge: reads the POLL's flags, not the condition's
40440d: jmp    0x404412           ; exit path
```

With the GC flag word zero (normal operation) the poll's `je` is taken to the
`jne`, which then tests "flag word != 0" = false → **the back edge is never
taken**. When the flag word is non-zero the poll stub runs first and the `jne`
reads whatever flags the stub left — arbitrary. Either way the loop exits
after one iteration, deterministically, in the normal (non-marking) case.

The frozen r13 binary emits the **byte-identical** poll site (same addresses
`0x4043c8`/`0x4043d2`/`0x4043d6`/`0x404407`, same instructions), which is why
this is pre-existing rather than a session regression.

### 4.4 Why only do-while

`while`/`for` loops put the condition in the loop **header**; their back edge
is an unconditional `Jump`, which reads no flags, so the poll's clobber is
harmless. do-while is the only construct whose back edge is a conditional
`Branch` (the condition lives in the latch block) — hence the only victim.

## 5. Fix options (backend agent's call)

The poll must stay: it is a required safepoint by design —
`src/lower/semantic_to_bytecode.rs:10017` `do_while_emits_body_cond_poll_back_edge_and_runs`
asserts the VM bytecode back edge is a `LoopPoll` safepoint (that test is
currently red for the unrelated top-level-`return` parse rejection — see §6).

1. **Refuse fusion on poll-bearing back-edge blocks (recommended, minimal).**
   `fused_cmp_for` already receives the block index `i`; add
   `if self.analysis.back_edge_blocks.contains(&i) { return None; }` (or thread
   the `back_edge` flag from `emit_blocks`, 10742, into it). The condition then
   materializes normally (`setcc`/`movzx` + reload/`test`) and the branch does
   its own compare after the poll. Cost: a handful of instructions per
   iteration, only on do-while loops. Soundness: the fusion is a pure
   optimization; disabling it cannot regress correctness.
2. **Preserve flags across the poll.** `lahf` before the poll's `cmpq`, `sahf`
   after it (SF/ZF/AF/PF/CF — every condition code the fused branch uses,
   including the F64 unordered codes). Keeps the fusion win; 2 extra
   instructions at every back-edge poll. Must not be placed inside the
   poll-stub call sequence.
3. **Emit the poll before the condition ops — not recommended.** The poll's GC
   map is the block's live-out set (the terminator's edge-move sources, per
   the comment at 10764–10767); those values are only live at the terminator,
   so an earlier emission would need different liveness and would change GC
   map semantics.

Whichever option is chosen, the invariant to write down is: *nothing emitted
between a compare and a flags-consuming terminator may modify flags — the
poll included*. A unit test compiling and running a do-while through
`X86Codegen` would pin it (see §7).

## 6. Related reds that are NOT this bug (already documented)

- `src/vm/taxonomy.rs` `source_do_while_*` (3 tests) and
  `src/lower/semantic_to_bytecode.rs` `do_while_emits_body_cond_poll_back_edge_and_runs`
  fail at **parse** — `Err("parse: 1:45: Illegal return statement")` — the
  top-level-`return` rejection (spec-correct; frontend agent's domain). They
  never reach execution, so they neither confirm nor clear the VM path. Same
  root cause as the 34 `lower::` failures and the `tests/evalruntime.rs`
  `runtime_eval_rejections_are_clean` stale expectation.
- VM tier `print` unknown-variable under `JX_FORCE_VM=1` (VM agent's domain)
  blocks ad-hoc VM-path repro of this program.

## 7. Test gap

There is **no native-path do-while test** anywhere in `src/` or `tests/`
except the integration case `cs_740` (`tests/final_net.rs:1159`), which is
red. That is why this miscompile survived. Suggested for the backend agent:

- a unit test in the `backend::x86_64` test module that compiles
  `let n=0; do { n=n+1; } while (n<3);` and asserts the result is 3 (and a
  `while(false)`-condition variant asserting 1, pinning the body-runs-once
  semantics that *is* correct);
- keep `cs_740` as the integration gate;
- optionally a fused-branch-with-poll case for a float condition
  (`do { x=x+1.0; } while (x<3.0)` → 3), since the F64 fuse path
  (`FusedCc::F64`, 10819–10821) has the same exposure.

## 8. Ownership

- Defect site: `src/backend/x86_64.rs` — backend agent. **Not edited by me.**
- Executing path context: `src/tiers/dispatch.rs:420` — read-only for this
  diagnosis.
- Lowering (`src/lower/ast_to_ssa.rs:6322`): mine, verified correct via
  `--dump-ir`; `lower::ast_to_ssa` 91/91 green.
- Repro artifacts: `/tmp/jx-import-repro/{dowhile,dw_ne,dw_f,dw_var,dw_p,wh,fp,inf,aft,side}.js`,
  `/tmp/dw.elf`, `/tmp/r13dw.elf`.