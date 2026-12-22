# Agent4 — earlier interpreter -> register VM: bulk code migration (2026-11-29)

## V11 latest verified isolated candidate

- Executable: `/mnt/sharedata/cargo-target/agent4-round55-compat-20261129/jx-legacy-string-v11`.
- SHA256 `4fb0c2b32bf104385ef7fef9cb8b7fe1d83f7e1b96dea7d121dae76dae5f2c49`.
- Exactly **5,630 distinct original official Test262 scenarios**, same source/harness and scenario IDs: V9 **3,578 verified VM passes** -> V11 **3,950 verified VM passes**, **+372 gained / ZERO previous-pass losses**, full evidence `ROUND57_VERIFIED_V11_BULK.json` (SHA256 `d6affa0b856e5a580fa6d0f7b83203669025a9e8fc6ba263aa48cead420426b1`).
- 13 migrated String families: 912 exact official scenarios, V9 80 -> V11 438 verified VM passes (**+358**). Previous 4,718 scenarios unchanged except **+14** Object descriptor gains due to newly present String functions.
- Frozen strict VM-only Test262: **1,314/1,314** retained, no failures or unverified. Owner accepted cohorts: relational 364/364, Temporal.Instant 18/18, padding 52/52, trimming 350/350, Reflect.construct 20/20, RegExp 256 pass+18 known host-unverified unchanged.
- Independent JS reference oracle: 71 Node/V8 primitive/error assertions, 68 pass in JX V11; the three remaining cases begin at a borrowed nullish String receiver and are **NOT** credited as passes. Full RegExp @@split and user observable callbacks are NOT certified. V11 error objects are raised in the builtin dispatch, but the `.call` path still exposes a foreign native-error escape for certain receiver cases.

## Two actual source algorithm imports

1. **Object batch:** `src/reference/interpreter/property_ops.rs` -> new `src/vm/ops_legacy_object.rs`: `Object.defineProperties`, `Object.create` descriptor arguments, `Object.hasOwn`, `Object.fromEntries`, `Object.getOwnPropertyDescriptors`. On identical 2,114 official Object scenario IDs, V7 552 -> V9 1,910 VM passes, **+1,358 / zero losses**; full V9 compared across 4,718 selected IDs recovered +1,360 due two extra descriptor tests. The V9 owner-safe `Object.create` callback boundary is a temporary scoped compatibility path, not a new interpreter.
2. **UTF-16 String batch:** `src/reference/interpreter/utf16_string.rs` -> new `src/vm/ops_legacy_string.rs`. Uses shared `crate::runtime::string` code-unit search, `unicode_normalization`, `icu_casemap`, and canonical JX VM Value/Heap. Implements `startsWith`, `endsWith`, `includes`, `repeat`, `concat`, `normalize`, `toLowerCase`, `toUpperCase`, `toLocaleLowerCase`, `toLocaleUpperCase`, plain-separator `split`, plain-search `replace`, `replaceAll`, plus intrinsic method metadata and real JS `Raise` outcomes. No AST execution fallback.

## Source and ownership

- One combined **614-line** V7->V11 migration patch `agent4-legacy-object-plus-string-v11-combined.patch`, SHA256 `eb36fbf3191a524d0c8a6161667294003d1d98af4b41e35399dbf5bb8fdb26a0`, clean-applicable to pinned V7 snapshot.
- Individually reviewable V7->V9 Object patch `agent4-legacy-object-bulk-v9-combined.patch` and V9->V11 String patch `agent4-legacy-string-bulk-v11-combined.patch` also preserved.
- **Not merged into live production**: Agents2/3 are concurrently modifying shared `src/vm/ops_objects.rs` / `ops_async.rs`; `git apply --check` of complete V11 patch now fails on `ops_objects.rs:306`. Do NOT reset, clobber or overwrite live owner changes to force passing tests; rebase minimal hunks in owner-controlled integration.
- Full official 104,193-scenario run is still in progress on DIFFERENT older pinned binary. The V11 5,630 selected scope is not the full engine compatibility percentage.

## Next highest-impact real blockers

- Move the reference `regexp_split.rs`, `regexp_replace.rs` and `regexp_symbol.rs` through the current VM callback/StateMap contracts; 204 String.split and 84 replace failures remain in V10's families, many require @@symbol hook and SpeciesConstructor, so cannot be simply delegated to Rust `str::split`.
- Root guest `ToPrimitive`, `ToPropertyDescriptor` getters, custom iterators, and replace callback continuations; never forge TypeError/pass or bypass the VM.
- Native-function own property descriptor materialization, full JS Exception propagation in `.call` and `.apply`, and true full-suite VM/Test262 / moving-GC integration gates.
