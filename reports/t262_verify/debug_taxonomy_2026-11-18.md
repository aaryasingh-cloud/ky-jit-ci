# t262 failure taxonomy — CURRENT debug binary (2026-11-18)

- Binary: `/mnt/temp/cargo-target/debug/jx`. sha256 observed: `5be27d8b…` (00:07 probe), `8198946a…` (sweep start 00:16:38), `657fa5ee…` (sweep end 00:19:08) — **the binary was rebuilt concurrently during the sweep (3 distinct hashes); pass/fail sets were nevertheless stable across 4 expressions runs (all 8013/8973); only interpreter error-message text differed on 22 lines.**
- Runner: `data/ky-jit/ir/reports/t262_verify/t262_verify_run.py` (run mode, 24 workers, 10 s timeout). Scope of taxonomy: `test/language/expressions` + `test/language/statements` `_failed.txt` (2050 failures total).
- `--check` probe: a try/throw program **executes** under `--check` on this debug binary (SSA lowering refuses try/throw → interpreter fallback runs it: printed `caught`/`done`, rc=0). Plain programs are parse+lower only (`ok: N function(s)` on stdout, no execution). Empirically `--check` on expressions == run mode: 8013/8973 (89.30% overall, 86.19% positive).
- Determinism: expressions re-run 4× (run, --check, det1, det2) → identical passed counts (8013) and identical failed file sets (det1 vs det2 `diff -q` clean).

## Headline (vs last debug-binary baselines)

| metric | last debug baseline | now (2026-11-18) |
|---|---|---|
| language/ overall | 65.12% | **86.83%** (16050/18485) |
| language/ positive | 54.71% | **82.95%** (11788/14211) |
| language/ negative | — | 99.72% (4262/4274) |
| expressions overall / positive | 69.43% / 57.34% (release) | **89.30% / 86.19%** (8013/8973; 5990/6950 pos) |
| statements overall / positive | 63.06% / 49.11% (release) | **84.16% / 79.76%** (5792/6882; 4276/5361 pos) |
| eval-code positive | 28.77% (release) | **85.62%** (250/292) |

Worst language dirs now: `import` 44.12% (module-flag skips dominate: 191 total, only 68 run), `source-text` 0/1, `global-code` 73.81%, `function-code` 72.81%, `identifiers` 76.12% (64 parse fails), `comments` 72.41%.

Built-ins (BI:) overall%: Math 97.25, Set 95.04, Date 93.28, JSON 87.95, Object(samp2000) 87.25, Promise 86.12, Array(samp2000) 84.87, Number 83.82, Map 79.41, BigInt 71.43, Symbol 69.39, String 66.31, Error 64.52, Function 61.30, **RegExp 34.01 (pos 26.50 — worst BI dir; 987 runtime + 150 fallback + 103 parse)**.

## Failure split (expressions+statements, 2050 failures)

| class | count | % |
|---|---|---|
| fallback-masked (SSA lowering refused AND interpreter also failed) | 1491 (1337 labeled `fallback` + 154 labeled `runtime` whose msg is `jx: ssa: <reason> | interpreter: …` without the word "fallback") | 72.7% |
| parse | 530 | 25.9% |
| genuine runtime (no SSA-refusal message) | 16 | 0.8% |
| timeout | 8 | 0.4% |
| negative-no-error | 5 | 0.2% |
| assert-fail | 0 | 0% |
| panic / signal | 0 | 0% |

## Top-10 root causes (ranked)

| # | count | root cause | example tests | repro | owning file (read-only grep) | suggested fix |
|---|---|---|---|---|---|---|
| 1 | 268 | **parse: classic `for` with destructuring decl + initializer rejected** — `for (const [x] = [1]; …; )` hits "expected `of`/`in` after a destructuring pattern" | `statements/for/dstr/const-ary-init-iter-close.js` | `cur_taxonomy/parse-for-dstr-init/repro1.js`, `repro2.js` | `src/frontend/parser.rs:1674` (also `:1709`) | in the `LBracket/LBrace` branch, if next token is `=` (not `of`/`in`), fall through to `parse_for_rest` with a pattern declaration instead of erroring |
| 2 | 283 | **SSA refuses async/generator/private functions** ("function `X` is async/generator/private, not lowered by the SSA path"); interpreter fallback then also fails on many of these tests | `expressions/arrow-function/dstr/ary-ptrn-elision.js` | `cur_taxonomy/ssa-async-gen-fn/repro1.js` (gen), `repro2.js` (async) | `src/lower/ast_to_ssa.rs:3214` | lower generators/async to the bytecode VM path (VM already has handler-table support) instead of whole-program refusal; fix the interpreter failures these tests expose |
| 3 | 231 | **SSA refuses class-method call without receiver** (extracted method called bare) | `expressions/arrow-function/dstr/ary-ptrn-elision-step-err.js` | `cur_taxonomy/ssa-class-method-no-receiver/repro1.js` | `src/lower/ast_to_ssa.rs:13479` | semantics are known (TypeError on `this`); emit a runtime TypeError at the call site instead of refusing the whole program |
| 4 | 205 | **SSA refuses `try`/`throw`** ("bytecode path lowers them to the VM handler table"); interpreter fallback fails on many | `expressions/addition/S11.6.1_A2.3_T1.js` | `cur_taxonomy/ssa-try-throw/repro1.js` | `src/lower/ast_to_ssa.rs:5350` | route try/throw programs to the bytecode VM path (already implemented) rather than refusing; biggest single lever after #1 |
| 5 | 125 | **SSA refuses "call target is not a function"** (statically non-function callee) | `expressions/arrow-function/lexical-super-property-from-within-constructor.js` | `cur_taxonomy/ssa-call-target-not-function/repro1.js` | `src/lower/ast_to_ssa.rs:13498`, `:13529` | emit a runtime TypeError check instead of whole-program refusal |
| 6 | 108 | **SSA refuses misc features** — `import()` dynamic import, `Object(...)` on primitives, BigInt coercions, etc. ("`X` is not supported by the SSA path") | `expressions/dynamic-import/always-create-new-promise.js`, `expressions/addition/coerce-bigint-to-string.js` | `cur_taxonomy/ssa-misc-not-supported/repro1.js` | `src/lower/ast_to_ssa.rs:7236`, `:12145`–`:12176` | add runtime-helper lowerings (dynamic import → promise helper; BigInt ToPrimitive paths) |
| 7 | 94 | **parse: `expected identifier, found X`** — e.g. `for (let.x of …)` / `let` as for-head LHS identifier | `statements/for/head-lhs-let.js`, `statements/for-in/head-lhs-let.js` | `cur_taxonomy/parse-expected-identifier/repro1.js` | `src/frontend/parser.rs:710`, `:736` | accept `let` (and contextual keywords) as identifier in non-strict for-head LHS positions |
| 8 | 84 | **parse: import attributes / proposal syntax** — `import.defer(…)` / `import.source(…)` → "Unexpected identifier 'defer'/'source'" | `expressions/dynamic-import/syntax/valid/…import-defer-…js` | `cur_taxonomy/parse-import-attrs/repro1.js` | `src/frontend/parser.rs:2386`, `:2390` | parse-and-ignore (or skip) `import.defer`/`import.source` proposal forms |
| 9 | 74 | **SSA refuses adding a NEW field to a fixed-shape object** ("object has no field `b`") — shape transition not supported | `expressions/delete/11.4.1-4.a-5.js`, `statements/with/S12.10_A1.10_T1.js` | `cur_taxonomy/ssa-object-no-field/repro1.js` | `src/lower/ast_to_ssa.rs:9596`, `:9925`, `:17610` | implement shape transition / add-property slow path (runtime helper) instead of refusal |
| 10 | 46 | **parse: `expected X, found identifier`** — `await using x = …` (and other using-declarations) unsupported | `statements/await-using/…_FIXTURE.js` | `cur_taxonomy/parse-expected-X-found-identifier/repro1.js` | `src/frontend/parser.rs:331` (`expect`, "expected {}, found {}") | support `using`/`await using` declarations (at least parse + lower to VM) |

Next tier (11–16): runtime "computed member access requires compile-time-known string key" 43 (`ast_to_ssa.rs:9581`, `:14894`); runtime "undefined variable" 35 (`ast_to_ssa.rs:4604`); SSA "object-literal getter/setter entries parsed but not lowered" 36 (`ast_to_ssa.rs:15454`); SSA "class generator/async member not lowered" 33 (`ast_to_ssa.rs:15809`); parse "labeled break/continue dropped" 33 (`parser.rs:472`, `:483`); SSA "class computed key not compile-time constant" 24 (`ast_to_ssa.rs:15822`).

## Notes for the next engine wave

- 72.7% of remaining language failures are **fallback-masked**: the SSA path refuses and the interpreter also fails. The refusal reasons are concentrated in ~10 lowering gaps (table above) — closing #1–#4 alone covers ~55% of all failures.
- Parse errors are 25.9%, dominated by the for-destructuring-init bug (#1, 268) — a one-branch parser fix.
- RegExp built-ins are the standout BI gap (34% overall; 987 runtime failures) — separate workstream.
- No panics, no signals, no assert-fails in expressions+statements on this binary.
