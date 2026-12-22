# Agent 3 — Round 64: the `jx_rt_*` family is self-contained in standalone images

**Date**: 2026-12-03
**Scope**: `src/backend/elf.rs`, `src/bin/jx/emit_artifact.rs`, `tests/elf.rs`,
`tests/metal_artifact.rs` — owned files only.
**Status**: landed and verified. One follow-up is handed off to the owner of
`src/backend/llvm/emit.rs` (§4).

---

## 1. The gap

A standalone AOT artifact had no definition of three members of the
`jx_rt_*` runtime-helper family:

| Symbol | Why it had no standalone definition |
|--------|-------------------------------------|
| `jx_rt_call` | an indirect call; the in-process shim declines every one until C1 lands |
| `jx_rt_pin_root` | a host-only pin; no Metal backend emits one |
| `jx_rt_root_shape` | the shape id behind a root handle; only the host's shape table answers |

`elf.rs::extern_symbols()` — the table that rewrites a baked host address to
the runtime symbol of the same name — did not list them, and `runtime.c`
defines none of them. So an image that baked one of their host addresses kept
it: a jump into the *build process's* address space. That is the exact class of
bug the standalone path exists to prevent.

The Metal artifact path was worse: `attach_runtime_support`
(`llvm/emit.rs:247`) merges the support object only when **every** undefined
symbol is in `RUNTIME_SUPPORT_SYMBOLS` (`llvm/emit.rs:225`, 8 names, these
three omitted), and `verify_standalone_object` (`llvm/emit.rs:1417`) then
refuses the object. One unknown symbol left even `jx_trap` unresolved, so the
refusal named all of them:

```
function g(x){return x+1;} function h(x){return x*3;}
function main(s){let f=g; if(s>0.5){f=h;} f(2); return 0;} main(1);
```
```
jx: LLVM object emission failed: artifact object leaves unresolved runtime
symbols: jx_rt_call, jx_trap — a standalone artifact has no host process to
resolve them, so it is refused rather than shipped as a binary that would
jump to a missing address
```

## 2. What landed

### 2.1 A freestanding support TU, embedded (`elf.rs`)

`RUNTIME_SUPPORT_SHIM_SOURCE` — a C translation unit held as a Rust string
constant, so emission needs no second file on disk and no build-system change.
It defines the three family members as **weak decliners** returning
`JX_RT_FALLBACK` (1):

* **Weak** so a future strong definition in `runtime.c` or the artifact's own
  support TU wins without a duplicate-symbol link error. Today nothing
  overrides them: `runtime.c` defines none of the family and the artifact
  support TU defines the other eight.
* **Declining** because that is the protocol's *refusal*, not a wrong answer.
  The generated code's failure exit then runs `jx_trap`, so the image reports a
  trap and exits 1 instead of jumping to an address nothing defines. It is the
  same fail-closed outcome the emit-time gate produces, reached one layer
  lower — which is why a definition here never turns a refusal into an answer.
  The in-process `jx_rt_call` declines every call until C1 lands
  (`metal_dispatch.rs:829`), so declining standalone is *consistent* with
  in-process behaviour, not a divergence.
* **Freestanding**: no libc, no headers, no statics — three returns. The object
  imports nothing, so it links into any image.

`runtime_support_shim_object()` compiles it once per process behind a
`OnceLock`, mirroring `compile_runtime()`. Two consumers take the same bytes:
the `-o` path merges it into the runtime object, and the Metal artifact path
links it into the deployed image — so both images carry one definition of the
family.

### 2.2 The `-o` path merges it (`elf.rs::compile_runtime`)

Switched from `cc -c runtime.c` to `cc -r runtime.c jx_rt_support.c` — a
partial link that concatenates the two TUs' sections and unions their symbol
tables. The mini-linker keeps linking a single object, and the support TU's
definitions land in the image next to `runtime.c`'s.

`extern_symbols()` gained the three entries, taking their host addresses from
`metal_dispatch`'s in-process shims. An entry the merged object does not
define is silently skipped by the rewrite, so the two halves are pinned by a
test: every name claimed must be defined, and every definition must be claimed.

### 2.3 The artifact path links it (`emit_artifact.rs::link_standalone`)

The cached support object is written into the per-call scratch directory as
`jx_rt_support.o` and added to the link line, after the guest object and
before the libraries:

```
cc -O2 -o <abs> jx_shim.c jx_guest.o jx_rt_support.o -lm
```

It only *defines* weak symbols, so its position cannot change what resolves —
only where the bytes land, and a fixed position is what keeps two links of the
same program identical.

### 2.4 Determinism

Both new inputs are named with **fixed** names inside a per-process scratch
directory, and the toolchain runs with that directory as its working directory
naming the file relatively. `cc` records the TU name as an `STT_FILE` symbol
and `ld` copies it into the image's `.strtab` verbatim, and
`.note.gnu.build-id` hashes the result — so a pid- or clock-derived *name*
would put a process-local value into the artifact's bytes. Uniqueness comes
from the directory, which never reaches a symbol table.

## 3. Evidence

Measured with the rebuilt binary
(`/mnt/sharedata/cargo-target/debug/jx`, md5
`bda1cd6eb273cfe61bdb4fb28268ce21`):

| Check | Result |
|-------|--------|
| `cargo build --bin jx` | clean |
| `cargo test --test elf` | 8 passed, 2 failed — both pre-existing (§5) |
| `cargo test --test metal_artifact` | 48 passed, 0 failed |
| `cargo test --lib backend::elf` | 3 passed, 0 failed |
| Legacy `-o` image carries the support TU's `.text` | 57 bytes present verbatim, 3 decliners |
| Artifact image defines the family | `W jx_rt_call` / `W jx_rt_pin_root` / `W jx_rt_root_shape`, no undefined `jx_rt_*` |
| Artifact image still runs under `env -i` | `1.5`, exit 0 |
| Artifact image size delta | +144 B (21632 B vs 21488 B) |
| `the_linked_image_is_byte_identical_across_processes` | green — 3 separate `jx` processes, every section identical |
| `the_object_and_manifest_are_byte_identical_across_processes` | green |

New tests:

* `elf.rs` lib: `the_runtime_helper_family_resolves_in_the_standalone_runtime`
  (every name claimed is defined, every definition is claimed) and
  `the_support_shim_imports_nothing` (freestanding: defines the family, imports
  nothing). The latter reads `.symtab` directly rather than through
  `parse_obj`, because a TU with no string literals emits no `.rodata` section
  at all — ordinary for `cc -c` output, and not something the production parser
  (which links `runtime.c`'s object, where the section always exists) has any
  reason to tolerate.
* `tests/elf.rs`: `elf_image_carries_the_runtime_helper_family` (the support
  TU's `.text` is in the emitted image byte for byte) and
  `elf_emits_are_deterministic` (two emits of one program are byte-identical).
* `tests/metal_artifact.rs`:
  `the_deployed_image_defines_the_whole_runtime_helper_family` — the names are
  *defined* (`st_shndx != 0`) and not imported, the definition is the support
  TU's own bytes, and the artifact still runs under `env -i` with the reference
  answer.

## 4. Hand-off: the artifact path still refuses `jx_rt_call`

**Owner**: `src/backend/llvm/emit.rs` (read-only for this task).

The live refusal stays, and it should: `attach_runtime_support` skips the merge
for exactly these three symbols and `verify_standalone_object` then refuses the
object, before `llvm_entry`'s own gate and before `emit_artifact.rs` ever
receives it. Nothing in the four owned files can reach it —
`merge_runtime_support` (`emit.rs:370`) is private.

The program above still fails on the artifact path with the same message, and
writes no artifact. That is the honest outcome: a standalone image has no host
process to hand an indirect call to, and the in-process shim declines every one
of them until C1 lands.

To close it, in `src/backend/llvm/emit.rs`:

1. Add the three names to `RUNTIME_SUPPORT_SYMBOLS` (`:225`).
2. Define them in `runtime_support_source()` (`:501`) — the support TU already
   compiled there. The definitions must be **weak decliners returning
   `JX_RT_FALLBACK`**, matching `backend::elf::RUNTIME_SUPPORT_SHIM_SOURCE`
   (which is now the reference definition of the family's standalone half, and
   is what the `-o` path and the artifact link line both carry). A strong
   definition in either TU is fine — the weak one drops out of the link — but a
   *strong* definition in both is a duplicate-symbol error.
3. Keep `verify_standalone_object` (`:1417`) refusing anything outside the
   widened list. The gate is what makes the decliner a fallback rather than a
   licence.

After that, the artifact path emits the program above and the image traps
(report + exit 1) rather than jumping to nothing.

## 5. Pre-existing failures (not from this change)

`elf_fannkuch` and `elf_nbody` fail on the `-o` path with lowering fallbacks:

```
a computed array index is not proven integral and in i32 range at compile time
`ToInt32` of a double value not proven to lie in [-2^31, 2^31)
```

Both reproduce on the **in-memory** Metal path (`--tier=metal-only`, which
never touches `elf.rs`), so they are lowering fallbacks in the shared front
end, not regressions from the C-compile change. Baseline before this work was
the same 6 passed / 2 failed.

Separately, `src/ir/pcssa/spp_adapter.rs` was mid-edit by another agent during
verification (3 compile errors, then 2, in `FallbackReason`'s `Display` impl
and a missing `EffectClass::min_effect`). Not owned here; the build-break
protocol was followed and the suites were re-run once it settles.

## 6. Kernel checksums

Unchanged — the standalone path is not on the kernel path, and the five
checksums were re-verified through the rebuilt binary:

```
fib=832040  mandelbrot=97350000  spectral=0  fannkuch=-29539  nbody=-5902
```

The test262 regression gate agrees on all five (`kernel mismatches: 0`,
`PASS=1089 FAIL=11` of 1100). Its 3 newly-failing entries are in `src/frontend/`
and `src/lower/` — another agent's active WIP — and are unreachable from this
change: `runtime_support_shim_object` is called only from
`emit_artifact.rs:763` (`--emit-artifact`), and `emit_elf` only from
`bin/jx.rs:528` (the `-o` path). Neither is on the `jx file.js` path the gate
exercises.