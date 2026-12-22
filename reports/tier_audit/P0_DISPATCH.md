# Strict execution identity — P0 migration

Default CLI and explicit hybrid: legacy native x86-64 compilation followed by
verified bytecode if admission fails before execution. No AST fallback.
`--tier=metal-only`: strict native-subset lane, **legacy x86-64**, not yet
PC-SSA/MSSA/LLVM Metal artifact certification. `--tier=vm-only`: verified VM,
no native or AST execution. `--tier=reference-only`: explicit offline oracle.
Explicit modes emit entry, successful completion and backend tags on stderr.
An entry tag alone is not a correctness verdict. No whole-script replay on
native side exit, even in hybrid: a verified VM continuation is not wired.
Modules and separate preludes are currently rejected in production lanes,
rather than executing a different Script and recording a false pass.
VM completion now renders directly from the bytecode VM heap, with no
reference interpreter allocation. The shared value types/heap layout still
need consolidation into the common runtime ABI.

The old 103,352-scenario reference audit and external reference ledgers are
historical reference evidence, not native passes. Keep those records unchanged.
The legacy compiled tag must not be conflated with verified LLVM Metal.
Native return ABI, semantic helpers, shared heap, per-function dispatch,
continuation reconstruction, native Test262 assertions and GC are open.
