// JX-IR command-line driver.
//
// Ties the pipeline together: parse → lower to SSA → compile to x86-64 →
// execute. This is the binary the benchmark harness invokes.
//
//   jx file.js            compile and run, print the program's result
//   jx --dump-ir file.js  print the SSA IR instead of running
//   jx --check file.js    parse + lower only, report success/failure
//   jx --pins file.js     compile and run, and report the pinned-set metric
//                         (one `fn: hot_path_pins = N (weighted)` line per
//                         function on stderr — AGENTS.md §0.2, CI gate P6)
//   jx --profile p file.js  compile and run with a PGO profile: the pinned-set
//                         weighting runs in PROFILE mode, scaling each pin by
//                         the profile's measured entry count for its function
//
// Exit status is 0 on success, 1 on a compile/run error, 2 on usage errors.

use std::process::ExitCode;

/// Mirror of the lowering's `HEAP_OVERFLOW_TRAP` (private there, mirrored
/// here so the driver can recognise it).
const HEAP_OVERFLOW_TRAP: u32 = 0x4000_0000;

/// Mirror of the lowering's `STORE_GROWTH_TRAP` (private there, mirrored
/// here so the driver can recognise it).
const STORE_GROWTH_TRAP: u32 = 0x5000_0000;

/// Mirror of the lowering's `CONST_ASSIGN_TRAP` (private there, mirrored
/// here). An assignment to a `const` binding traps with this id; JS throws a
/// catchable TypeError there, and a program that reached the compiled path
/// contains no `try`/`catch` (the SSA path refuses those wholesale), so the
/// error is uncaught — reported as a clean `Err`, never a signal, and never
/// a second execution attempt (native has already performed guest effects).
const CONST_ASSIGN_TRAP: u32 = 0x5000_0001;

/// Mirror of `x86_64::STACK_OVERFLOW_TRAP` (private there, mirrored here so the
/// driver can recognise it). Unbounded recursion is an uncaught `RangeError` in
/// JS, so the driver reports node's message instead of a bare trap id: the
/// guard fires after the native frames are gone, which is exactly why no replay
/// can recover the message from the VM.
const STACK_OVERFLOW_TRAP: u32 = 0x4000_0002;

// `libc` does not export the `stdout` FILE* on this target, so it is declared
// here for the stdout buffering in `run` (freopen/fflush need it). In glibc
// `stdout` is a global *variable* of type `FILE*`, not a function — declaring
// it as an `fn` would call the variable's address as code.
extern "C" {
    #[link_name = "stdout"]
    static STDOUT_FILE: *mut libc::FILE;
}

/// True for the trap ids that mean "the compiled path declined this program at
/// run time; the generic path must run it instead" — never a program error.
fn is_generic_fallback_trap(trap: u32) -> bool {
    trap == HEAP_OVERFLOW_TRAP || trap == STORE_GROWTH_TRAP
}

/// True when `fid` names a host helper that writes to stdout (a Map/Set print,
/// or the `has`/`delete` Bool and `get`-value prints). Such a call drives the
/// program's own output, so the driver must not also echo `<main>`'s return
/// value — the same rule a `Print` op already follows.
fn is_print_helper_fid(fid: u32) -> bool {
    use jx_ir::backend::x86_64::*;
    matches!(
        fid,
        FID_MAP_PRINT
            | FID_SET_PRINT
            | FID_PRINT_BOOL
            | FID_MAP_PRINTVAL
            | FID_MAP_PRINTVAL_KEY
    )
}

/// Production dispatch has two execution engines; the reference lane is
/// selected explicitly for differential/oracle work only.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CliTier { Hybrid, MetalOnly, LegacyNativeOnly, VmOnly, ReferenceOnly }
#[cfg(feature="llvm-backend")]
#[path="jx/llvm_entry.rs"]
mod llvm_entry;
#[cfg(feature="llvm-backend")]
#[path="jx/emit_artifact.rs"]
mod emit_artifact;
impl CliTier {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "hybrid" => Some(Self::Hybrid),
            "metal-only" => Some(Self::MetalOnly),
            "legacy-native-only" => Some(Self::LegacyNativeOnly),
            "vm-only" => Some(Self::VmOnly),
            "reference-only" => Some(Self::ReferenceOnly),
            _ => None,
        }
    }
}
fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut dump_ir = false;
    let mut check_only = false;
    let mut parse_only = false;
    let mut module_goal=false;
    let mut prelude_path:Option<String>=None;
    let mut lower_err_only = false;
    let mut requested_tier: Option<CliTier> = None;
    let mut requested_backend: Option<jx_ir::backend::metal_dispatch::NativeBackend> = None;
    let mut pins = false;
    let mut path: Option<String> = None;
    let mut output: Option<String> = None;
    let mut profile_path: Option<String> = None;

    let mut it = args.iter().peekable();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--dump-ir" => dump_ir = true,
            "--check" => check_only = true,
            "--parse-only" => parse_only = true,
            "--module" => module_goal=true,
            "--prelude" => match it.next(){
                Some(p)=>prelude_path=Some(p.clone()),
                None=>{eprintln!("jx: --prelude requires a path");return ExitCode::from(2);}
            },
            // Diagnostics-only: report the SSA lowering's own error and stop,
            // without executing any guest code. Lets failure taxonomy
            // observe the exact restricted-native lowering refusal.
            "--lower-err" => lower_err_only = true,
            "--tier" => {
                if requested_tier.is_some(){eprintln!("jx: duplicate --tier");return ExitCode::from(2);}
                requested_tier=it.next().and_then(|x|CliTier::parse(x));
                if requested_tier.is_none(){eprintln!("jx: invalid --tier");return ExitCode::from(2);}
            }
            s if s.starts_with("--tier=") => {
                if requested_tier.is_some(){eprintln!("jx: duplicate --tier");return ExitCode::from(2);}
                requested_tier=CliTier::parse(&s[7..]);
                if requested_tier.is_none(){eprintln!("jx: invalid --tier");return ExitCode::from(2);}
            }
            // `--backend=` selects the Metal code generator. Resolved through
            // the same strict `backend_from_flag` the dispatcher contract
            // names, so an unknown value is a named error listing the
            // accepted spellings and a backend this build does not have is a
            // "not built" reason — never a silent fallback to LLVM.
            "--backend" => {
                if requested_backend.is_some(){eprintln!("jx: duplicate --backend");return ExitCode::from(2);}
                let value = match it.next() {
                    Some(v) => v.as_str(),
                    None => {
                        eprintln!("jx: --backend requires a value: llvm or cranelift");
                        return ExitCode::from(2);
                    }
                };
                match jx_ir::backend::metal_dispatch::backend_from_flag(value) {
                    Ok(b) => requested_backend = Some(b),
                    Err(e) => { eprintln!("jx: {e}"); return ExitCode::from(2); }
                }
            }
            s if s.starts_with("--backend=") => {
                if requested_backend.is_some(){eprintln!("jx: duplicate --backend");return ExitCode::from(2);}
                // The guard proved the prefix, so the split cannot fail; an
                // empty value reaches the resolver, which names it.
                let value = backend_flag_value(s).unwrap_or_default();
                match jx_ir::backend::metal_dispatch::backend_from_flag(value) {
                    Ok(b) => requested_backend = Some(b),
                    Err(e) => { eprintln!("jx: {e}"); return ExitCode::from(2); }
                }
            }
            "--pins" => pins = true,
            "--profile" => match it.next() {
                Some(p) => profile_path = Some(p.to_string()),
                None => {
                    eprintln!("jx: --profile requires a path");
                    print_usage();
                    return ExitCode::from(2);
                }
            },
            "-o" => match it.next() {
                Some(p) => output = Some(p.to_string()),
                None => {
                    eprintln!("jx: -o requires an output path");
                    print_usage();
                    return ExitCode::from(2);
                }
            },
            // Alias for `--tier=metal-only -o <out>`: the standalone AOT
            // artifact path. Same output files, spelled as one flag.
            "--emit-artifact" => match it.next() {
                Some(p) => {
                    output = Some(p.to_string());
                    if requested_tier.is_none() {
                        requested_tier = Some(CliTier::MetalOnly);
                    }
                }
                None => {
                    eprintln!("jx: --emit-artifact requires an output path");
                    print_usage();
                    return ExitCode::from(2);
                }
            },
            "-h" | "--help" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            s if s.starts_with('-') => {
                eprintln!("jx: unknown option `{}`", s);
                print_usage();
                return ExitCode::from(2);
            }
            s => {
                if path.is_some() {
                    eprintln!("jx: unexpected extra argument `{}`", s);
                    return ExitCode::from(2);
                }
                path = Some(s.to_string());
            }
        }
    }

    // `--backend=` is published where every Metal constructor already looks:
    // `MetalDispatcher::new`, `llvm_entry::prepare`'s ledger label and
    // `realized_backend_label` all resolve the backend from `JX_BACKEND`.
    // Writing the flag there — overwriting whatever the environment said —
    // is what makes an explicit flag win over `JX_BACKEND`, and keeps the
    // label the driver prints and the backend that actually compiled the
    // code from ever disagreeing. With no flag the environment is left
    // untouched, so `JX_BACKEND` alone still selects a backend exactly as
    // before, and with neither the default (LLVM) stands.
    if let Some(b) = requested_backend {
        std::env::set_var("JX_BACKEND", b.name());
    }
    let force_vm=std::env::var("JX_FORCE_VM").is_ok();
    if force_vm && requested_tier.is_some_and(|t|t!=CliTier::VmOnly) {
        eprintln!("jx: JX_FORCE_VM conflicts with explicit --tier");return ExitCode::from(2);
    }
    let diagnostic_native=lower_err_only||check_only||dump_ir;
    let tier=requested_tier.unwrap_or(if force_vm || tier1_enabled() || tier2_enabled(){CliTier::VmOnly}else if diagnostic_native{CliTier::LegacyNativeOnly}else{CliTier::Hybrid});
    if diagnostic_native && matches!(tier,CliTier::VmOnly|CliTier::ReferenceOnly) {
        eprintln!("jx: SSA diagnostics require native mode");return ExitCode::from(2);
    }
    if output.is_some()&&(matches!(tier,CliTier::VmOnly|CliTier::ReferenceOnly)||module_goal||prelude_path.is_some()) {
        eprintln!("jx: standalone native output does not support this tier, module or separate prelude");return ExitCode::from(2);
    }
    // Tier tracing is OPT-IN only. `--tier=…` used to imply it, which made
    // every explicit-tier run write `JX-TIER-ENTER:`/`JX-TIER:`/`JX-BACKEND:`
    // lines to stderr while node is silent — an observable divergence for any
    // script or CI job that diffs stderr. `JX_TRACE_TIER=1` (or the alias
    // `JX_TIER_TRACE=1`) turns the trace back on; nothing else does.
    let tier_trace=tier_trace_enabled();
    let path = match path {
        Some(p) => p,
        None => {
            eprintln!("jx: no input file");
            print_usage();
            return ExitCode::from(2);
        }
    };

    let source = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("jx: cannot read `{}`: {}", path, e);
            return ExitCode::from(2);
        }
    };

    // `-o <path>` writes a standalone artifact instead of executing in memory.
    if let Some(out_path) = output {
        if tier==CliTier::MetalOnly{
            // JX-Metal standalone AOT: LLVM IR → relocatable object →
            // linked native executable that needs no LLVM at run time, plus
            // the C3 manifest. A program the Metal bridge declines, or whose
            // object still imports a runtime helper, is refused here with a
            // clear error and no file is written.
            #[cfg(not(feature="llvm-backend"))]
            {
                eprintln!("jx: standalone Metal emission requires the llvm-backend feature");
                return ExitCode::FAILURE;
            }
            #[cfg(feature="llvm-backend")]
            {
            // The artifact emitter is LLVM-only: shipping Cranelift bytes
            // under a flag that named Cranelift would be the silent
            // wrong-backend build the strict resolver exists to prevent,
            // so the combination is refused before any file is written.
            if let Some(reason)=standalone_backend_refusal(requested_backend, true) {
                eprintln!("jx: {reason}");
                return ExitCode::from(2);
            }
            if tier_trace{eprintln!("JX-BACKEND: llvm21-metal (standalone artifact)");}
            return match emit_artifact::emit(&source, &out_path) {
                Ok(r) => {
                    if tier_trace{eprintln!("{}", emit_artifact::describe(&r));}
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("jx: {}", e);
                    ExitCode::FAILURE
                }
            };
            }
        }
        // The legacy emitter is the x86_64 one — neither Metal backend — so
        // an explicit `--backend=` is refused rather than ignored.
        if let Some(reason)=standalone_backend_refusal(requested_backend, false) {
            eprintln!("jx: {reason}");
            return ExitCode::from(2);
        }
        if tier_trace{eprintln!("JX-BACKEND: legacy-x86_64 (standalone emission)");}
        return match emit_standalone(&source, &out_path) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("jx: {}", e);
                ExitCode::FAILURE
            }
        };
    }

    // `--profile <path>` loads a PGO profile and drives the pinned-set
    // weighting in PROFILE mode: the metric's per-pin weight becomes the
    // profile's measured entry count for the enclosing function rather than
    // the static structural estimate. Loaded here — after the `-o` branch, so
    // a standalone build is untouched — and handed to `run`, which is the only
    // path that prints the metric. Without the flag nothing is loaded and the
    // compile is byte-identical to before.
    let profile = match &profile_path {
        Some(p) => match load_profile_for_cli(p) {
            Ok(prof) => Some(prof),
            Err(e) => {
                eprintln!("jx: cannot load profile `{}`: {}", p, e);
                return ExitCode::from(2);
            }
        },
        None => None,
    };

    match run(
        &source,
        std::path::Path::new(&path),
        module_goal,
        prelude_path.as_deref(),
        dump_ir,
        check_only,
        parse_only,
        pins,
        profile.as_ref(),
        lower_err_only,
        tier,
        tier_trace,
        requested_backend,
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("jx: {}", e);
            ExitCode::FAILURE
        }
    }
}

/// Load a PGO profile written by `pgo::drift::persistence::save_profile` and
/// convert it to the runtime `Profile` the pinned-set weighting consumes.
fn load_profile_for_cli(path: &str) -> Result<jx_ir::ssa::braun::Profile, String> {
    let serialized = jx_ir::pgo::drift::persistence::load_profile(std::path::Path::new(path))?;
    Ok(serialized.to_runtime_profile())
}

fn usage_line() -> &'static str {
    "usage: jx [--dump-ir|--check|--parse-only|--module|--prelude path|--lower-err|--pins] [--tier=hybrid|metal-only|vm-only|reference-only] [--tier=legacy-native-only] [--backend=llvm|cranelift] [--profile p] [-o out|--emit-artifact out] file.js"
}

fn print_usage() {
    eprintln!("{}", usage_line());
}

/// The value of a `--backend=<v>` argument, or `None` for any other
/// spelling (the bare `--backend` form is handled by its own match arm, and
/// `--backendx` must stay an unknown option rather than a prefix match).
fn backend_flag_value(arg: &str) -> Option<&str> {
    arg.strip_prefix("--backend=")
}

/// Why a `--backend=` choice cannot be honored on a standalone emission
/// path, or `None` when it can.
///
/// The Metal artifact emitter is LLVM-only, and the other emitter is the
/// legacy x86_64 one — neither is Cranelift. Shipping the other backend's
/// bytes under a flag that named this one is exactly the silent mismatch
/// the strict resolver exists to prevent, so both combinations are refused
/// with a reason that names what the path does emit.
fn standalone_backend_refusal(
    backend: Option<jx_ir::backend::metal_dispatch::NativeBackend>,
    metal_artifact: bool,
) -> Option<String> {
    let b = backend?;
    if metal_artifact {
        if b == jx_ir::backend::metal_dispatch::NativeBackend::Llvm {
            None
        } else {
            Some(format!(
                "standalone Metal artifact emission supports --backend=llvm only; \
                 --backend={} cannot be emitted as an artifact",
                b.name()
            ))
        }
    } else {
        Some(format!(
            "--backend={} selects the Metal backend; this emission path is the legacy x86_64 emitter",
            b.name()
        ))
    }
}

/// The first *host runtime helper* call in the program that an emitted image
/// **cannot** carry, as `(function name, helper FId)` — a call whose callee is an
/// `Op::FuncAddr` in the reserved range (`HOST_HELPER_FID_BASE`) and whose FId
/// `elf::relocated_host_helper` answers `None` for.
///
/// Such a call resolves, in the backend, to an address in *this* process, so it
/// runs correctly in memory; a standalone image can only reach the helpers
/// `elf::extern_symbols` relocates. The FId is returned rather than a bool so
/// `elf::host_helper_feature` can name the construct in the refusal message.
///
/// The `relocated_host_helper` test happens **per call**, not once for the first
/// helper found: a program can call a relocatable helper (a `"a" + b`) *and* an
/// unrelocatable one (`eval(t)`), and stopping at the first would emit the image
/// anyway. Measured before that was fixed: `var s="1+"; var t=s+"1"; var
/// x=eval(t);` emitted an image whose `jx_eval_compile` twin printed
/// `a runtime \`eval\` is not supported in a standalone build` at run time
/// instead of being refused at build time. VRegs are block-local in this IR (a
/// block's params occupy `0..params.len()` and its op `j` occupies
/// `params.len()+j`), so the callee's defining op is found in the same block.
fn host_helper_call(functions: &[jx_ir::ssa::braun::Function]) -> Option<(&str, u32)> {
    use jx_ir::ssa::braun::Op;
    for f in functions {
        for b in f.blocks.as_slice() {
            let np = b.params.len();
            for op in b.ops.as_slice() {
                let Op::Call { callee, .. } = op else {
                    continue;
                };
                let idx = callee.0 as usize;
                if idx < np {
                    continue;
                }
                if let Some(Op::FuncAddr { fid }) = b.ops.as_slice().get(idx - np) {
                    if fid.0 >= jx_ir::backend::x86_64::HOST_HELPER_FID_BASE
                        && jx_ir::backend::elf::relocated_host_helper(fid.0).is_none()
                    {
                        return Some((f.name.as_str(), fid.0));
                    }
                }
            }
        }
    }
    None
}

/// Detect a compiler-inserted legacy semantic fallback site *before*
/// executing any native instruction. AstLowerer::emit_trap_site always
/// emits three adjacent operations: ConstInt(1), ConstInt(0), I32Div,
/// referring to the two immediately preceding result registers. JS division
/// itself lowers to floating-point division; this sequence is a deliberate
/// compiler marker, not an ordinary JavaScript integer division.
///
/// Even if the site is unreachable, choose verified bytecode pre-entry.
/// This is conservative but avoids whole-program replay after guest effects.
/// The first compiler-inserted generic-fallback site, as `(function name, the
/// index of the pattern's first op)` — the `ConstInt(1), ConstInt(0), I32Div`
/// triple `AstLowerer::emit_trap_site` emits for a construct the SSA lowering
/// deliberately declines to compile (a call through a provably non-function
/// callee, a store of a new property into a fixed-shape object, a class method
/// called without a receiver, and — the one that matters most in practice — a
/// numeric coercion of a value whose type the lowering cannot prove, such as
/// `t.v` where `t.v` is a `JxValue` field).
///
/// The site is *sound by design*: when it is reached, the trap stub records its
/// id and the driver re-runs the program on the verified bytecode VM, which
/// performs the construct correctly. Two things depend on that:
///
///   * `run` must detect the site **before** executing any native instruction
///     (`legacy_ssa_has_generic_fallback_site` decides pre-entry), because after
///     a guest effect a replay would double it; and
///   * a standalone `-o` image must never contain one, because an image carries
///     no VM to fall back to. Compiling it anyway is what made
///     `bench/jx/micro/recursion_tree.js` emit an image that printed
///     `runtime trap 1073741825 (a guard failed)` instead of `224287`: the trap
///     id is `x86_64::DIV_ZERO_TRAP` (`0x4000_0001`), the real divisor is the
///     marker's own `ConstInt(0)`, and the in-memory run never reaches it
///     because the driver hands that function to the VM
///     (`JX-GRANULAR-FALLBACK: … -> per-function native (verified bytecode)`).
fn legacy_ssa_has_generic_fallback_site(functions:&[jx_ir::ssa::braun::Function])->bool {
    generic_fallback_site(functions).is_some()
}

/// `legacy_ssa_has_generic_fallback_site`, with the site named.
fn generic_fallback_site(
    functions: &[jx_ir::ssa::braun::Function],
) -> Option<(&str, usize)> {
    use jx_ir::ssa::braun::Op;
    for f in functions {
        for b in f.blocks.as_slice() {
            let ops = b.ops.as_slice();
            for (i, window) in ops.windows(3).enumerate() {
                if let (
                    Op::ConstInt { value: 1, .. },
                    Op::ConstInt { value: 0, .. },
                    Op::I32Div { left, right },
                ) = (&window[0], &window[1], &window[2])
                {
                    if left.0 as usize == b.params.len() + i
                        && right.0 as usize == b.params.len() + i + 1
                    {
                        return Some((f.name.as_str(), i));
                    }
                }
            }
        }
    }
    None
}

/// Detect a self-accumulating string build inside a loop, before entry.
///
/// The legacy x86-64 backend copies every string it builds into a fixed 64 MiB
/// bump arena. A loop that keeps appending to one string (`s += "ab"`) copies
/// the whole prefix on every iteration, so it writes O(n^2) bytes and exhausts
/// the arena at a modest `n` (measured: the 64 MiB wall is reached at n = 8192).
/// The backend traps there, but by then earlier `print`s have already reached
/// stdout, and a native trap after an escaped effect cannot be replayed on the
/// verified JX-VM (see the `emitted_bytes` refusal in `run`): the run exits 1
/// with truncated output. `tests/diff/string_build_native_diff.js` printed 5 of
/// its 72 lines and exited 1 on the default tier while `--tier=vm-only` and node
/// answer all 72. The VM builds the same string with a rope in linear space and
/// never touches the fixed arena, so this class belongs on the VM from the
/// start.
///
/// The shape is exact and narrow even though the exhausting trip count is
/// unknown: a loop header that carries a string in its block parameters (the
/// accumulator phi) plus a call inside a loop body (string concatenation is a
/// host-helper call). No numeric kernel and no `bench/jx` benchmark carries a
/// string across a loop header -- every one has zero `Latin1String` /
/// `UTF16String` / `RopeString` block parameters -- so this declines exactly the
/// string-builder class and nothing the native tier compiles today. Fail-closed:
/// a decline runs the verified bytecode, whose answer is always correct.
fn string_accumulation_decline(functions: &[jx_ir::ssa::braun::Function]) -> Option<String> {
    use jx_ir::ssa::braun::Op;
    fn is_string(t: &jx_ir::Type) -> bool {
        matches!(
            t,
            jx_ir::Type::Latin1String | jx_ir::Type::UTF16String | jx_ir::Type::RopeString(_)
        )
    }
    for f in functions {
        let string_loop_param = f.blocks.as_slice().iter().any(|h| {
            h.loop_header == Some(h.id) && h.params.iter().any(|(_, t)| is_string(t))
        });
        if !string_loop_param {
            continue;
        }
        let loop_call = f.blocks.as_slice().iter().any(|b| {
            b.loop_depth > 0
                && b.ops
                    .as_slice()
                    .iter()
                    .any(|op| matches!(op, Op::Call { .. }))
        });
        if loop_call {
            return Some(format!(
                "fallback: function `{}` accumulates a string across a loop (a self-accumulating string build writes O(n^2) bytes and exhausts the native string arena, which has no post-output VM replay); the verified JX-VM builds it with a rope",
                f.name
            ));
        }
    }
    None
}

/// Compile `source` and write a standalone Linux x86-64 ELF to `out_path`
/// (chmod +x) instead of executing in memory. The emitted binary prints
/// exactly what `jx file.js` prints.
///
/// The pipeline up to compilation mirrors `run`: parse, lower, the same
/// Bool/Null print rewriting, and the same print-table build + object-print
/// retyping, so a standalone binary routes object/array/function prints through
/// the runtime helpers. The shape field names and function names that table
/// carries are serialized into the binary's .rodata by `elf::emit_elf` (a
/// standalone process has no driver tables). Cross-function and globals fixups
/// are done by `elf::emit_elf` against the executable's own addresses, not the
/// in-memory path's. Like `run`, it reports the pinned-set metric to stderr —
/// under `JX_FFI_PINS`, since `-o` has no `--pins` flag.
fn emit_standalone(source: &str, out_path: &str) -> Result<(), String> {
    use jx_ir::backend::elf;
    use jx_ir::frontend;
    use jx_ir::lower::AstLowerer;
    use jx_ir::region::Region;

    // 1. Parse.
    let program = frontend::parse(source)?;

    // 2. Lower to SSA.
    let mut region = Region::new();
    let mut lowered = AstLowerer::new(&mut region).lower_program(&program)?;

    // 2a-bis. A standalone binary has no host process to call into. The helpers
    //     it can reach are exactly the ones `elf::extern_symbols` relocates,
    //     which are the ones `runtime.c` implements — and `elf::emit_elf`
    //     itself verifies that no baked-in host-helper address survives into the
    //     image. A program that calls *another* helper could only be emitted as
    //     a jump into this process's address space, so it is refused here, by
    //     name, before any file is written.
    //
    //     The message names the helper and the construct that pulled it in. It
    //     used to name a runtime `eval` for every case, which sent anyone
    //     debugging a `print(true)` or a `"a" + b` in entirely the wrong
    //     direction, and it used to refuse even the string and print helpers the
    //     image carries — `var a="a"; print(a+"b");` was turned away.
    if let Some((fname, fid)) = host_helper_call(&lowered.functions) {
        let (helper, feature) = elf::host_helper_feature(fid);
        let why = if fid == jx_ir::backend::x86_64::FID_EVAL_COMPILE {
            "it is the whole T0 compiler (parse, lower, x86-64 codegen) and exists only \
             inside the driver process, so an emitted image cannot carry it"
        } else {
            "its implementation is part of the driver's own Rust runtime and the \
             freestanding runtime an emitted image carries does not implement it"
        };
        return Err(format!(
            "cannot emit a standalone `-o` image for this program: `{fname}` calls the \
             runtime helper `{helper}` (needed for {feature}), and {why}. Run the program \
             with `jx <file>` to execute it on the in-memory tiers, or remove that feature \
             from the program"
        ));
    }

    // 2a-ter. A construct the SSA lowering *declined* to compile — it emits a
    //     `ConstInt(1), ConstInt(0), I32Div` marker whose only purpose is to trap
    //     so the driver can rerun the program on the verified bytecode VM (see
    //     `generic_fallback_site`). A standalone image has no VM, so the marker
    //     would simply trap there: an image reporting
    //     `runtime trap 1073741825 (a guard failed)` and exiting 1 where the
    //     in-memory tiers answer correctly. Refusing is the honest outcome, and
    //     the message names the class of construct instead of guessing.
    if let Some((fname, _)) = generic_fallback_site(&lowered.functions) {
        return Err(format!(
            "cannot emit a standalone `-o` image for this program: `{fname}` contains a \
             construct the SSA lowering declines to compile (it plants an unconditional \
             trap for it) — a numeric coercion such as `t.v` or `a + b` whose operand type \
             it cannot prove from the static types, a call through a provably non-function \
             callee, a new property on a fixed-shape object, or a class method called \
             without a receiver. In memory that trap hands the function to the verified \
             bytecode VM, which performs the construct correctly; an emitted image carries \
             no VM, so the same program would print `runtime trap 1073741825 (a guard \
             failed)` and exit 1. Run the program with `jx <file>` to execute it on the \
             in-memory tiers"
        ));
    }

    // 2a-pre. Snapshot the pinned-set metric on the IR exactly as the lowerer
    //     emitted it, before any driver pass (2b/2c retyping, 2c-bis SROA
    //     promotion) may rewrite it — the same point, and the same reason, as
    //     the in-memory driver's 2a-pre: the metric is a property of the
    //     lowering, and promoting a non-escaping object literal deletes the
    //     `GuardShape` sites it would have counted. Keyed by `FId` so the
    //     report below stays aligned whatever the promotion does.
    let pinned_snapshot: std::collections::HashMap<u32, (u32, f64)> = lowered
        .functions
        .iter()
        .map(|f| {
            let r = jx_ir::tiers::t1_speculative::compute_pinned_set(f, None);
            (f.id.0, (r.pins, r.weighted))
        })
        .collect();

    // 2b. Same Bool/Null print rewriting the in-memory path runs, so a
    //     standalone binary renders `true`/`false`/`null` identically.
    let print_rewritten =
        rewrite_bool_null_prints(&mut lowered.functions, &lowered.shapes, &mut region);

    // 2c. Same print-table build + object-print retyping the in-memory path
    //     runs, so the backend routes object/array/function prints through the
    //     runtime helpers (which read the tables serialized into .rodata).
    let var_names = inferred_var_names(&program, &lowered.functions);
    let print_table = build_print_table(&lowered.functions, &lowered.shapes, &var_names);
    retype_object_prints(&mut lowered.functions, &lowered.shapes, &print_table.rets);
    // ...and publish it, exactly as `run`'s step 2c does. The compiles below
    // learn the per-shape field rendering codes (`publish_shape_field_kinds`) and
    // the class `extends` links every synthesized subclass constructor's
    // `super()` call proves (`publish_shape_parent_links`), and **both read this
    // table**: without it a standalone `-o` image's shape table would carry no
    // kind for an inherited field, so `class D extends B {}` would render
    // `B`'s double as its IEEE-754 bit pattern in the image while the in-memory
    // tiers rendered `2.5`. `elf::emit_elf` serialises the resolved codes into
    // the image, so the two renderers must start from the same proof.
    let print_table: &'static jx_ir::backend::x86_64::JxPrintTable = Box::leak(Box::new(print_table));
    jx_ir::backend::x86_64::set_print_table(print_table);

    // 2c-bis. P2 escape analysis + SROA promotion, published for the standalone
    //     compile exactly as the in-memory driver publishes it: one fixed point
    //     per function, `promote` applied, the fixed point re-run on the
    //     promoted IR, and that result leaked (rule 11), so `X86Codegen::new`
    //     below compiles the promoted IR and stack-allocates only the remaining
    //     `NoEscape` objects.
    {
        let mut table: std::collections::HashMap<u32, &'static jx_ir::opt::escape::EscapeResult> =
            std::collections::HashMap::new();
        for f in lowered.functions.as_mut_slice().iter_mut() {
            let fid = f.id.0;
            let r = jx_ir::opt::escape::analyze(&*f);
            // SROA promotion is an optimization, never a correctness
            // requirement: the backend's alloca path handles an un-promoted
            // allocation. So if `promote` ever panics (e.g. on a zero-field
            // object literal), keep the un-promoted function and carry on —
            // a compiler panic must never become a program crash.
            //
            // The same rule covers a function step 2b rewrote: its new arm and
            // continuation blocks thread values across fresh edges, and
            // `promote` mis-rewrites a promotion whose pointer travels over one
            // of them — it deletes the allocation but leaves the receiving
            // parameter object-typed, then feeds that parameter the field's
            // `null` constant. Measured: `var o={n:null}; print(o.n);
            // print(o.n===null);` segfaulted in memory (and in an emitted
            // image) because the `guard_shape` that followed dereferenced
            // address 0. Keeping such a function on the alloca path is the
            // correctness floor.
            let sroa_ok = !print_rewritten.contains(&fid);
            let prev_hook = std::panic::take_hook();
            std::panic::set_hook(Box::new(|_| {}));
            let promoted = if sroa_ok {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    jx_ir::opt::escape::promote(&*f, &r)
                }))
            } else {
                Err(Box::new("SROA skipped: the print rewrite owns this CFG")
                    as Box<dyn std::any::Any + Send>)
            };
            let _ = std::panic::take_hook();
            std::panic::set_hook(prev_hook);
            match promoted {
                Ok(promoted) => {
                    let r2: &'static jx_ir::opt::escape::EscapeResult =
                        Box::leak(Box::new(jx_ir::opt::escape::analyze(&promoted)));
                    table.insert(fid, r2);
                    *f = promoted;
                }
                Err(_) => {
                    // Un-promoted: publish the analysis of the function as it
                    // stands and leave the allocation to the alloca path.
                    table.insert(fid, Box::leak(Box::new(r)));
                }
            }
        }
        jx_ir::backend::x86_64::set_escape_table(Box::leak(Box::new(table)));
    }

    // 3. Compile each function to x86-64. The region outlives the code.
    //    The pinned-set metric is a *diagnostic*: it goes to stderr, and only
    //    when asked for. `-o` has no `--pins` flag, so the opt-in is the same
    //    environment switch the library path uses (`src/ffi.rs`) and the
    //    in-memory driver's `--pins`. It used to print one line per function on
    //    every `-o` build with no switch at all, which made an emitted build
    //    look like it was reporting something the user had requested.
    let report_pins = std::env::var_os("JX_FFI_PINS").is_some();
    let mut compiled: Vec<jx_ir::ssa::braun::CompiledCode> = Vec::new();
    for f in &lowered.functions {
        let code = jx_ir::backend::x86_64::X86Codegen::new(&mut region, f).compile();
        if report_pins {
            let (pin_count, pin_weighted) = pinned_snapshot
                .get(&f.id.0)
                .copied()
                .unwrap_or_else(|| {
                    let r = jx_ir::tiers::t1_speculative::compute_pinned_set(f, None);
                    (r.pins, r.weighted)
                });
            eprintln!(
                "{}: hot_path_pins = {} ({})",
                f.name,
                pin_count,
                fmt_weighted(pin_weighted)
            );
        }
        compiled.push(code);
    }

    // Echo mode, mirroring the in-memory driver: it prints <main>'s return
    // value only when the program issued no print of its own.
    let prints = program_prints(&lowered.functions);
    let echo_mode: u8 = if prints || matches!(lowered.main_completion_type, Some(jx_ir::Type::Undefined)) {
        0
    } else if matches!(lowered.main_completion_type, Some(jx_ir::Type::F64 | jx_ir::Type::OrderedF64 | jx_ir::Type::NonNaNNonNegZeroF64)) || returns_f64(&lowered.functions[0]) {
        2
    } else {
        1
    };

    // Function names, indexed by `fid - 1` (parallel to the emitted functions),
    // with node's name inference for anonymous function expressions/arrows and
    // object-field functions -- exactly the map the in-memory path publishes.
    // (`var_names` itself was computed with the print table, which uses it for
    // an anonymous class expression's constructor prefix.)
    let mut func_names: Vec<String> = Vec::with_capacity(lowered.functions.len());
    for f in &lowered.functions {
        let mut name = f.name.clone();
        if name.is_empty() || name == "<anonymous>" {
            if let Some(inferred) = var_names.get(&f.id.0).cloned() {
                name = inferred;
            } else if let Some(inferred) =
                inferred_field_name(&lowered.functions, &lowered.shapes, f.id)
            {
                name = inferred;
            }
        }
        func_names.push(name);
    }
    let tables = elf::PrintTables {
        shape_names: print_table.shapes.iter().map(|s| s.names.clone()).collect(),
        // Parallel to `shape_names`: `""` is "this shape has no class prefix".
        // The in-memory renderer keeps it as an `Option`, the serialized table
        // as a zero-length entry.
        shape_ctors: print_table
            .shapes
            .iter()
            .map(|s| s.ctor.clone().unwrap_or_default())
            .collect(),
        func_names,
    };

    let bytes = elf::emit_elf(&compiled, lowered.global_slots, echo_mode, &tables)?;

    // Write through a sibling temporary and rename: an emitted image appears at
    // `out_path` complete or not at all. A failed or interrupted emit must never
    // leave a truncated file that `./out` would happily try to run — the user
    // would read a SIGSEGV or a partial program as "the build worked". The
    // temporary is removed on every failure path below.
    let tmp_path = format!("{}.jx-emit-{}", out_path, std::process::id());
    let cleanup = |e: String| -> String {
        let _ = std::fs::remove_file(&tmp_path);
        e
    };
    std::fs::write(&tmp_path, &bytes)
        .map_err(|e| cleanup(format!("cannot write `{}`: {}", out_path, e)))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o755))
            .map_err(|e| cleanup(format!("cannot set permissions on `{}`: {}", tmp_path, e)))?;
    }
    std::fs::rename(&tmp_path, out_path).map_err(|e| {
        cleanup(format!(
            "cannot install the emitted image at `{}`: {}",
            out_path, e
        ))
    })?;
    Ok(())
}

/// The entry point the `FID_EVAL_COMPILE` host helper calls: read the source
/// string generated code handed over, compile it through the T0 runtime
/// compiler, run it, and answer its completion value.
///
/// A plain `extern "sysv64" fn` rather than a closure, exactly as
/// `tiers::t2_pic`'s `PIC_RESOLVER` is: the helper reads a process-global slot,
/// and a slot cannot hold a closure's environment. Everything the compile needs
/// is rebuilt per call (a scratch region and module), so nothing has to be
/// captured — which is also what keeps the live program's arena from being
/// borrowed across a call that re-enters the compiler from inside its own
/// generated code.
///
/// Every failure is reported through `record_eval_reject`, which records the
/// trap the driver turns into a clean non-zero exit, and answers the
/// `undefined` sentinel alongside it. That sentinel *is* observed — a program
/// whose own `print` consumes the call's result prints it before the driver
/// stops at the trap — which is the same residue §7.3 item 45 records for a
/// guard trap: the trap is clean (exit 1, a specific message, no signal), the
/// stdout that preceded it is not empty. Aborting mid-execution is not an
/// option here (`e2e::run` executes generated code inside the test runner), so
/// the residue stands and is documented rather than hidden.
extern "sysv64" fn jx_eval_compile_host(src: *const u8, direct: i64) -> i64 {
    // A string value is a pointer to NUL-terminated bytes (the layout
    // `ConstString` hands out and `jx_print_str` writes), so the source is read
    // the same way. The bound keeps a malformed one from running off the end of
    // a page, and a non-UTF-8 run is a rejection rather than a panic.
    let source = match read_c_string(src, 1 << 20) {
        Ok(s) => s,
        Err(e) => {
            jx_ir::backend::x86_64::record_eval_reject(format!("runtime eval: {}", e));
            return jx_ir::backend::x86_64::UNDEF_SENTINEL as i64;
        }
    };
    match jx_ir::dynamic::t0_runtime::compile_and_run_eval(&source, direct != 0) {
        Ok(v) => v,
        Err(e) => {
            jx_ir::backend::x86_64::record_eval_reject(e);
            jx_ir::backend::x86_64::UNDEF_SENTINEL as i64
        }
    }
}

/// Read a NUL-terminated string of at most `limit` bytes out of `p`.
fn read_c_string(p: *const u8, limit: usize) -> Result<String, String> {
    if p.is_null() {
        return Err("the source string is null".to_string());
    }
    let mut len = 0usize;
    unsafe {
        while len < limit && *p.add(len) != 0 {
            len += 1;
        }
        if len == limit {
            return Err(format!("the source string is longer than {} bytes", limit));
        }
        let bytes = std::slice::from_raw_parts(p, len);
        String::from_utf8(bytes.to_vec())
            .map_err(|_| "the source string is not valid UTF-8".to_string())
    }
}

/// Verify bytecode and run the VM once. Completion rendering is performed
/// on its own heap without creating a reference interpreter.
fn run_vm_tier(
    source: &str, echo: bool, module_goal:bool, trace:bool,
    allow_native_v2:bool,
) -> Result<&'static str, String> {
    run_vm_tier_source(source,echo,module_goal,trace,allow_native_v2,Granular::Off)
}

/// Environment flag for the granular (per-function) native fallback.
///
/// * unset — **default**: the fallback is taken for a program whose verified
///   bytecode carries **no exception handler table**, and — per function — for
///   a handler-carrying program whose hot code is handler-free (see
///   [`Granular::Safe`] and [`handler_class_admit`]);
/// * `1`/`true`/`on` — take it for every program;
/// * `0`/`false`/`off`/`no` — never take it: the pre-existing interpreter
///   fallback, byte for byte, which is what the A/B pair and the
///   `default-off byte-identical` gate measure.
const GRANULAR_FLAG: &str = "JX_GRANULAR_FALLBACK";

/// How far the granular fallback may go.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Granular {
    /// Never: the pre-existing interpreter fallback.
    Off,
    /// A handler-free program, and (since 2026-12-28) a handler-carrying
    /// program whose hot code is handler-free, may be admitted to the
    /// per-function native unit; anything else keeps the interpreter. See
    /// [`handler_class_admit`] for the exact rule.
    ///
    /// This remains a *soundness* boundary rather than a tuning knob: a program
    /// whose hot body owns the handler table needs the VM's unwinding
    /// machinery, and that is precisely the path the per-function native unit
    /// hands back to the JX-VM per operation, so it keeps the interpreter
    /// exactly as before. The former per-unit gate was stricter than the
    /// soundness argument required: on the 1100-test test262 regression list
    /// every program the granular path answered differently from the
    /// interpreter carried a `try`/`throw` handler table, and this gate keeps
    /// every *hot* handler body on the VM -- but the equivalence is measured
    /// (see [`handler_class_admit`]), not assumed.
    Safe,
    /// Every program, unwinding or not (`JX_GRANULAR_FALLBACK=1`).
    Always,
}

/// Read [`GRANULAR_FLAG`].
///
/// Unset, empty, or an unrecognised value is the **safe default** — a typo
/// must never silently turn the aggressive mode on. Only the explicit
/// `1`/`true`/`on`/`yes` words select [`Granular::Always`], and only the
/// explicit `0`/`false`/`off`/`no` words select [`Granular::Off`].
fn granular_policy() -> Granular {
    match std::env::var_os(GRANULAR_FLAG) {
        None => Granular::Safe,
        Some(v) => {
            let s = v.to_string_lossy();
            if s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("on")
                || s.eq_ignore_ascii_case("yes")
            {
                Granular::Always
            } else if s == "0" || s.eq_ignore_ascii_case("false")
                || s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("no")
            {
                Granular::Off
            } else {
                Granular::Safe
            }
        }
    }
}

/// May a program that carries an exception-handler table be admitted to the
/// per-function native unit under [`Granular::Safe`]?
///
/// Execution was always per function; tier *selection* used to be per unit, so
/// one `try` anywhere -- in a sibling that runs once, in dead code -- cost the
/// whole program the LLVM `compiled` tier and, here, the interpreter. Measured
/// on the census's `tryfn.js` (hot numeric loop in `hot()`, the `try` in a
/// sibling `safe()` called once): the interpreter answers it in 7 653 ms and
/// the per-function native unit in 590 ms (**13.0x**), checksum exact. This is
/// that gate, expressed as a **hot-code rescue** so it stays fail-closed:
///
/// * a unit with **no** handler table is admitted exactly as before (the
///   whole-pipeline cost model decides downstream);
/// * a unit **with** a handler table is admitted only when
///   (a) no handler-bearing body owns a hot region -- a body with a backward
///       branch, the shape whose parks are paid per iteration
///       (`bench/jx/micro/trycatch.js`: 242 ms as verified bytecode vs
///       2 684 ms natively, **11.1x**, because its hot loop *is* the handler
///       body), and
///   (b) at least one handler-free body *is* hot -- otherwise there is no hot
///       code to rescue, and the interpreter, whose cost is per executed
///       operation, costs nothing worth the risk.
///
/// So a hot handler-free body keeps its native code (`tryfn.js`) while a hot
/// body that owns the `try` keeps the interpreter (`trycatch.js`) -- exactly the
/// case where the native handler path must not be trusted with the program's
/// answer. A cold handler body is compiled by the emitter *with* its handler
/// table (BASELINE R8), never "as if handler-free", and the native unwinder is
/// node-exact at scale: 20 000 caught throws, nested `finally`, a throw three
/// frames deep, `finally` completing over a `return`/`throw`, per-iteration
/// catch closures and rethrow chains are byte-identical to node v22.24.0, with
/// and without the demote latch.
///
/// Declining is fail-closed: the interpreter's answer is the correctness floor.
/// `JX_GRANULAR_FALLBACK=1` keeps its historical meaning (compile the unit
/// anyway) and is not routed through this gate.
fn handler_class_admit(module: &jx_ir::vm::bytecode::BytecodeModule) -> bool {
    let mut hot_handler_free = false;
    let mut handler_bodies = 0usize;
    for f in &module.functions {
        let hot = jx_ir::backend::baseline::estimate_function(f).loop_blocks > 0;
        if f.handlers.is_empty() {
            hot_handler_free |= hot;
        } else {
            handler_bodies += 1;
            if hot {
                return false;
            }
        }
    }
    handler_bodies == 0 || hot_handler_free
}

fn tier1_enabled() -> bool {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    { jx_ir::backend::baseline::is_enabled() }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    { false }
}

/// Tier-2 (feedback-native) gate: `JX_TIER2`, default OFF. When unset this is
/// false and the driver's execution path is byte-identical to a build without
/// `backend/tier2` — the module is never consulted. Tier-2 runs only when
/// Tier-1 has not already claimed the program, because the body Tier-2 selects
/// IS a Tier-1 body.
fn tier2_enabled() -> bool {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    { jx_ir::backend::tier2::is_enabled() }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    { false }
}

// ---------------------------------------------------------------------------
// Pre-entry admission: the guard-dependent **string** class
// ---------------------------------------------------------------------------
//
// ## Why a second rule exists
//
// The whole-pipeline cost model above (`baseline::decline_to_vm`) charges the
// operations the Tier-1 emitter has **no lane** for. It is blind to the second
// way a native body loses: an operation that *has* a lane, but whose lane is a
// **guard** — a primitive string operation whose receiver the body never proved
// to be a string (`s.length`, `s.charCodeAt(i)`, `s[i]`, `s.split(",")`). The
// lane exists, so the cost model counts it as native work; at run time it clears
// its guard and **parks** on the JX-VM through the runtime-handler shim, and a
// body that parks keeps clearing the interpreter's per-site property caches
// (`Interpreter::run_verified_module` drops `ic_sites`/`decoded` when the module
// arena changes, which every park does). The measured effect on this engine is
// large and one-sided:
//
// | program | default tier | whole program on the JX-VM | Δ (VM − native) |
// |---|---|---|---|
// | `bench/strings.js`            | 18.68 s | 14.93 s | **−20 %** |
// | `bench/jx/micro/strings.js`   | 0.60 s  | 0.54 s  | −10 % |
// | `bench/jx/micro/regex.js`     | 4.04 s  | 3.42 s  | **−15 %** |
// | `bench/jx/micro/array_hof.js` | 1.46 s  | 1.41 s  | −3 % (noise) |
// | `bench/jx/micro/typed_arrays.js` | 0.10 s | 0.15 s | +50 % (**native keeps it**) |
// | `bench/jx/micro/recursion_tree.js` | 3.33 s | 5.60 s | +68 % (**native keeps it**) |
// | `bench/jx/perf_prop_miss_long.js` | 0.67 s | 2.36 s | +252 % (**native keeps it**) |
// | `bench/richards_small.js`     | 9.49 s  | 15.43 s | +63 % (**native keeps it**) |
//
// (measured in interleaved round-robin windows, the duplicate-arm noise floor
// per probe in §1/§8 of the lane's STATUS.md; every arm answers
// byte-identically — checksums in the same tables.)
//
// So a body whose hot region is made of guard-dependent **string** operations is
// *not* a native body on this engine: it pays the guards, parks, demotes at the
// latch, and hands the rest of the frame to the JX-VM — the verified bytecode is
// the faster and always-correct path. Deciding that **before entry** is what
// makes it sound: a declined *entry* cannot be handed back mid-run, while
// compiling the unit and demoting later can only lose.
//
// ## Why the charge set is exactly "string operations"
//
// The bytecode carries **no receiver type**, so the only static trace of a
// string operation is the member *name* the lowerer put in the constant pool
// (plus the three primitive-string opcodes, which the lowerer emits only when it
// has already proved the receiver). A broader charge set was implemented and
// **falsified by measurement**: charging property stores and every method call
// also declined `bench/richards_small.js`, which the native tier answers **63 %
// faster** than the JX-VM (it stores 7.5 M properties and makes 3 M method calls
// per run — all through lanes whose guards hit). Not charged, therefore:
//
// * property **reads** (`perf_prop_miss_long` is 3.5×, `perf_prop_miss_hot`
//   2.3×, `perf_register_string_get` ~1.3× faster natively),
// * property **stores** and ordinary **method calls** on program objects
//   (`richards_small` +63 % natively, `micro/classes`, `micro/json`,
//   `micro/closures`, `micro/async_chain`),
// * **element** operations (`typed_arrays` is a native win; the same opcode
//   serves a typed view, a dense array and a string index),
// * **plain calls** (`f(x)` — the native register-call lane answers them; a
//   `micro/recursion_tree` hot loop is nothing but plain calls and is 68 %
//   faster natively),
// * the global **environment record** (a top-level `var` store stays native: a
//   pure-numeric 600 k loop that pays one per iteration is 12× faster natively
//   than on the JX-VM).
//
// `length` is **not** in the name set for the same reason: `x.length` is a
// property read, and `perf_register_string_get` (`object.longField.length` in a
// 200 k loop) is a native win.
//
// ## Fail-closed
//
// * No loop at all → `None` (a straight-line body keeps today's behaviour).
// * `JX_NATIVE_PROP_DECLINE=0` → `None`, byte-identical to the pre-change
//   driver.
// * A declined unit runs the **verified bytecode**, which is the correctness
//   floor: the answer cannot change, only the engine that produces it.
const PROP_DECLINE_ENV: &str = "JX_NATIVE_PROP_DECLINE";

// ---------------------------------------------------------------------------
// The abrupt-completion class (handler-table programs): a rule that was measured
// and WITHDRAWN — kept here as the record, not as code
// ---------------------------------------------------------------------------
//
// `Granular::Safe` (the default) keeps a program that carries an exception
// handler table on the interpreter as a whole unit. `JX_GRANULAR_FALLBACK=1`
// admits it to per-function native and, by the scope rule above, leaves the
// admission model out of the decision for that class — so the cost that
// dominates the `trycatch` shape is unaddressed, and it is worth recording why
// no driver-side rule can address it: `Throw` is **not** an opcode with "no
// lane". The emitter lowers it natively (`emit_completion` → `jx_bl_unwind`)
// inside a handler-bearing body and parks it (`emit_vm_op`) inside a
// handler-free one.
//
// A third rule was therefore written and measured: decline a handler-table
// program when some handler-free body contains `Instr::Throw`. It does what it
// was written for — `bench/jx/micro/trycatch.js` goes from `tier1` (3.13 s, 90 034
// parks at ~32 µs) back to the interpreter (0.265 s, the default's answer) —
// and it is **withdrawn anyway**, because it breaks the force's contract:
//
// * the lowerer emits a synthetic `«harness_throw»` stub
//   (`lower/semantic_to_bytecode.rs:3550`, "JX host stub called before the
//   harness defined it") into **every** program, so the predicate fires for
//   every handler-table program: measured 69/69 of the corpus, and
//   `tests/diff/bound_receiver_diff.js` — which carries a handler table but no
//   user `throw` — went `tier1 → vm`;
// * `tests/baseline_throw.rs` and `tests/bound_method_receiver.rs` exist to pin
//   the **native** unwinder under `JX_GRANULAR_FALLBACK=1` and assert
//   `JX-TIER: tier1` (`baseline_throw.rs`: "a test that accepted a *decline*
//   would not pin the fix"); the rule fails both suites.
//
// So the force keeps its documented meaning — compile it anyway — and the
// `trycatch` cost stays a measured property of the force, not a policy decision
// this driver can make. The lever that would fix it is the park price itself
// (13.6–32 µs against ~1 µs of VM dispatch), which is `backend/baseline`, not
// this file. Numbers and the reproduction are in the lane's STATUS.md.

/// The permille threshold of [`PROP_DECLINE_ENV`]'s rule
/// (`JX_NATIVE_PROP_SHARE`, clamped to ≤ 1000).
const PROP_SHARE_ENV: &str = "JX_NATIVE_PROP_SHARE";

/// The measured threshold: a hot region whose guard-dependent **string**
/// operations reach 25 ‰ of its (loop-weighted) operations, with at least one
/// such operation per iteration.
///
/// The number is set by measurement, not by taste. Every program measured to
/// lose on the native tier charges well over it here (`bench/strings.js` 96 ‰,
/// `micro/strings` 133 ‰, `micro/regex` 98 ‰, `bench/string_microbench.js`
/// 200 ‰), and every program measured to win natively charges **0 ‰** (the
/// numeric kernels, `perf_prop_miss_*`, `perf_register_*`, `typed_arrays`,
/// `recursion_tree`, `richards_small`, `richards`, and now `micro/array_hof`,
/// whose only charged name was the ambiguous `slice`). The band between the two
/// is empty on the measured corpus; the per-program shares the driver prints
/// (`JX-ADMISSION-PARK-PROFILE`) are the calibration evidence and are tabulated
/// in the lane's STATUS.md, and `JX_NATIVE_PROP_SHARE` re-runs the same
/// decision at another threshold without a rebuild.
const PROP_SHARE_PERMILLE: u32 = 25;

/// Weight of a block covered by a backward branch (a loop body), mirroring the
/// baseline cost model's `LOOP_WEIGHT` (private there). Weight, never a
/// product, so nested loops do not compound.
const PROP_LOOP_WEIGHT: u64 = 8;

/// The member names that mark a hot region as a **string** region.
///
/// Every entry is a method that exists on `String.prototype` and **not** on
/// `Array.prototype`: `charCodeAt`/`charAt`/`split`/`replace`/`trim`/… The
/// bytecode carries no receiver type, so the member *name* is the only static
/// trace of a string operation; a name that also names an `Array.prototype`
/// method (`slice`/`indexOf`/`lastIndexOf`/`includes`/`concat`) or only an
/// array method (`join`) cannot be attributed to a string receiver from the
/// name alone, so charging it over-declines array-heavy programs (measured:
/// `micro/array_hof` runs `a.slice(...)` in its hot loop and was charged as a
/// string region and declined to the JX-VM; the two tiers measure the same on
/// it). The unambiguous names below still detect the measured
/// losing class (the `bench/strings.js` kernels and `micro/{strings,regex}`,
/// which all use `split`/`charAt`/`replace`/`charCodeAt`/…); it deliberately
/// leaves out `length` (a read), `toString`/`valueOf`/`hasOwnProperty` (used by
/// ordinary object programs) and every array method — an unrecognised name is
/// simply *not charged*, which keeps today's behaviour.
const STRING_MEMBER_NAMES: &[&str] = &[
    "charAt",
    "charCodeAt",
    "codePointAt",
    "startsWith",
    "endsWith",
    "substring",
    "substr",
    "split",
    "replace",
    "replaceAll",
    "match",
    "matchAll",
    "search",
    "toUpperCase",
    "toLowerCase",
    "toLocaleUpperCase",
    "toLocaleLowerCase",
    "trim",
    "trimStart",
    "trimEnd",
    "padStart",
    "padEnd",
    "repeat",
    "localeCompare",
    "normalize",
];

/// One unit's static park profile (see the section comment above).
#[derive(Debug, Clone)]
struct ParkProfile {
    /// The function's name, for the trace line.
    name: String,
    /// Loop-weighted operation count of the hot region.
    loop_ops: u64,
    /// Loop-weighted guard-dependent string operations.
    park_ops: u64,
    /// `park_ops / loop_ops` in permille.
    share_permille: u32,
    /// Blocks covered by a backward branch.
    loop_blocks: u32,
    /// The function's block count (context for the trace line).
    blocks: u32,
}

/// Why the driver refused native admission for a program.
///
/// Both variants mean the same thing to the caller — *run the verified
/// bytecode, compile nothing* — and differ only in the evidence they carry
/// (`JX-ADMISSION-COST` vs `JX-ADMISSION-PARK-CLASS` in the trace).
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
enum AdmissionDecline {
    /// The baseline's delegated-operation share (an opcode with no lane).
    ParkShare(jx_ir::backend::baseline::AdmissionEstimate),
    /// The driver's guard-dependent string share.
    ParkClass(ParkProfile),
}

/// The string payload of one constant-pool entry, when it has one.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn constant_str<'a>(
    consts: &'a [jx_ir::vm::bytecode::Constant],
    k: usize,
) -> Option<&'a str> {
    match consts.get(k)? {
        jx_ir::vm::bytecode::Constant::Str(s) => Some(s.as_str()),
        _ => None,
    }
}

/// Is this constant-pool entry one of [`STRING_MEMBER_NAMES`]?
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn is_string_member(consts: &[jx_ir::vm::bytecode::Constant], k: usize) -> bool {
    constant_str(consts, k).map_or(false, |n| STRING_MEMBER_NAMES.contains(&n))
}

/// Estimate one function's hot-region string-operation share.
///
/// One forward pass over the function in layout order: block weights first (the
/// baseline model's rule), then the charged operations, with two small maps that
/// recover the *member name* of a fetch whose key arrived in a register
/// (`s.charCodeAt` lowers to `Str key` + `GetProp` + `CallThis`, and the `Str`
/// sits in the prologue, so the maps are per function, not per block).
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn estimate_park_profile(func: &jx_ir::vm::bytecode::BytecodeFunction) -> ParkProfile {
    use jx_ir::vm::Instr as I;
    let n = func.blocks.len();
    // Loop regions: a backward branch `b -> t` (a `LoopPoll`/`Jmp`/`Jcc` whose
    // target is at or before the block that terminates it) makes `t..=b` a
    // loop. Same weighting rule as the baseline model.
    let mut weight = vec![1u64; n];
    for (b, block) in func.blocks.iter().enumerate() {
        let mut region: Option<usize> = None;
        for i in &block.instrs {
            let target = match i {
                I::LoopPoll { target } | I::Jmp { target } | I::Jcc { target, .. } => {
                    Some(*target as usize)
                }
                _ => None,
            };
            if let Some(t) = target {
                if t <= b && region.map_or(true, |r| t < r) {
                    region = Some(t);
                }
            }
        }
        if let Some(t) = region {
            for w in weight.iter_mut().take(b + 1).skip(t) {
                *w = (*w).max(PROP_LOOP_WEIGHT);
            }
        }
    }
    // Register -> constant index of the string it was last loaded with, and
    // register -> constant index of the key a member fetch produced it from.
    let slots = func.register_count as usize + 1;
    let mut key_of: Vec<Option<usize>> = vec![None; slots];
    let mut callee_key: Vec<Option<usize>> = vec![None; slots];
    let get_key = |m: &Vec<Option<usize>>, r: jx_ir::vm::Reg| -> Option<usize> {
        m.get(r as usize).copied().flatten()
    };
    let mut loop_ops = 0u64;
    let mut park_ops = 0u64;
    let mut loop_blocks = 0u32;
    for (b, block) in func.blocks.iter().enumerate() {
        let w = weight[b];
        let hot = w > 1;
        if hot {
            loop_blocks += 1;
        }
        for i in &block.instrs {
            if hot {
                loop_ops += w;
            }
            // The charge: a primitive string lane, a member fetch or method
            // call whose *name* is a string member, or an opcode with no lane.
            let charged = match i {
                I::StrLen { .. } | I::StrCharAt { .. } | I::StrSlice { .. } => true,
                I::GetProp { key, .. } => get_key(&key_of, *key)
                    .map_or(false, |k| is_string_member(&func.constants, k)),
                I::GetPropConst { key, .. } => is_string_member(&func.constants, *key as usize),
                I::CallMethodConst { method, .. } => {
                    is_string_member(&func.constants, *method as usize)
                }
                I::CallThis { callee, .. } => get_key(&callee_key, *callee)
                    .map_or(false, |k| is_string_member(&func.constants, k)),
                other => jx_ir::backend::baseline::parks_on_the_vm(other.opcode()),
            };
            if hot && charged {
                park_ops += w;
            }
            // Then advance the maps: values are read first (a `Mov` may name
            // its own destination), cleared for every register this
            // instruction defines, and re-set for the one it is.
            let new_key = match i {
                I::Str { k, .. } | I::Const { k, .. } => Some(*k as usize),
                I::Mov { src, .. } => get_key(&key_of, *src),
                _ => None,
            };
            let new_callee = match i {
                I::Mov { src, .. } => get_key(&callee_key, *src),
                I::GetProp { key, .. } => get_key(&key_of, *key),
                I::GetPropConst { key, .. } => Some(*key as usize),
                _ => None,
            };
            for d in i.defs() {
                if let Some(slot) = key_of.get_mut(d as usize) {
                    *slot = None;
                }
                if let Some(slot) = callee_key.get_mut(d as usize) {
                    *slot = None;
                }
            }
            match i {
                I::Str { dst, .. } | I::Const { dst, .. } => {
                    if let Some(slot) = key_of.get_mut(*dst as usize) {
                        *slot = new_key;
                    }
                }
                I::Mov { dst, .. } => {
                    if let Some(slot) = key_of.get_mut(*dst as usize) {
                        *slot = new_key;
                    }
                    if let Some(slot) = callee_key.get_mut(*dst as usize) {
                        *slot = new_callee;
                    }
                }
                I::GetProp { dst, .. } | I::GetPropConst { dst, .. } => {
                    if let Some(slot) = callee_key.get_mut(*dst as usize) {
                        *slot = new_callee;
                    }
                }
                _ => {}
            }
        }
    }
    let share_permille = if loop_ops == 0 {
        0
    } else {
        ((park_ops as u128 * 1000) / loop_ops as u128) as u32
    };
    ParkProfile {
        name: func.name.clone(),
        loop_ops,
        park_ops,
        share_permille,
        loop_blocks,
        blocks: n as u32,
    }
}

/// The share threshold (see [`PROP_SHARE_ENV`] / [`PROP_SHARE_PERMILLE`]).
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn prop_share_threshold() -> u32 {
    std::env::var_os(PROP_SHARE_ENV)
        .and_then(|v| v.to_string_lossy().trim().parse::<u32>().ok())
        .filter(|p| *p <= 1000)
        .unwrap_or(PROP_SHARE_PERMILLE)
}

/// Is the string admission rule allowed to decline? (`=0` restores the
/// pre-change driver byte for byte.)
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn prop_decline_enabled() -> bool {
    match std::env::var_os(PROP_DECLINE_ENV) {
        None => true,
        Some(v) => {
            let s = v.to_string_lossy();
            !(s == "0"
                || s.eq_ignore_ascii_case("false")
                || s.eq_ignore_ascii_case("off")
                || s.eq_ignore_ascii_case("no"))
        }
    }
}

/// The worst (highest-share) function profile of the module, if any function has
/// a loop at all. Diagnostic only: no threshold is applied here.
///
/// Every body is counted, including the generator/async bodies the emitter
/// declines. That is deliberately conservative: such a body cannot park, so
/// counting it can only *decline* a program — and a declined program runs the
/// verified bytecode, which is what the default does for this class anyway.
/// Measured on the current tree, admitting that class is a loss, not a win:
/// `bench/jx/micro/generators.js` (whose worst body is its generator
/// `«gen»filterg`, 166 ‰) is **2.525 s on the JX-VM** and **2.876 s** when the
/// force compiles the rest of it, so the estimate is left as it is.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn worst_park_profile(module: &jx_ir::vm::bytecode::BytecodeModule) -> Option<ParkProfile> {
    let mut worst: Option<ParkProfile> = None;
    for f in &module.functions {
        let p = estimate_park_profile(f);
        if p.loop_ops == 0 {
            continue;
        }
        let better = worst
            .as_ref()
            .map_or(true, |w| p.share_permille > w.share_permille);
        if better {
            worst = Some(p);
        }
    }
    worst
}

/// Should this module be **declined pre-entry** because its hot region is made
/// of guard-dependent string operations?
///
/// `None` — admit (no loop, no charged operation, or the rule is off);
/// `Some(profile)` — the worst function's profile, which names why.
///
/// Like [`jx_ir::backend::baseline::decline_to_vm`] the whole program is
/// declined rather than one function: the entry body cannot be handed back to
/// the JX-VM mid-run, so the decision has to be made before compiling.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn prop_decline(profile: Option<&ParkProfile>) -> Option<ParkProfile> {
    if !prop_decline_enabled() {
        return None;
    }
    // The rule's premise is the demote latch: a body that parks is demoted and
    // its remaining frame handed to the JX-VM, where the per-site property ICs
    // are gone. An operator who turned the latch off (`JX_NATIVE_DEMOTE=0`)
    // asked for the parks to be answered in place, so the premise does not
    // hold and the body keeps its native code (this is also what the park-lane
    // measurement arms in the test suite rely on).
    if !jx_ir::backend::baseline::demote_enabled() {
        return None;
    }
    let threshold = prop_share_threshold();
    let p = profile?;
    // A charged operation has to be both present (≥ one per iteration on
    // average) and a real share of the hot region.
    if p.park_ops < PROP_LOOP_WEIGHT || p.share_permille < threshold {
        return None;
    }
    Some(p.clone())
}

fn run_vm_tier_source(
    source: &str, echo: bool, module_goal:bool, trace:bool,
    allow_native_v2:bool,
    granular:Granular,
) -> Result<&'static str, String> {
    use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
    use jx_ir::reference::interpreter::Value;

    let run = || -> Result<&'static str, String> {
        let prog = if module_goal {jx_ir::frontend::parse_module_program(source)} else {parse_legacy(source).map(|(p,_)|p)}.map_err(|e| format!("parse: {e}"))?;
        let lowered = if module_goal {
            BytecodeLowerer::lower_isolated_module(&prog)?
        } else {
            BytecodeLowerer::lower_program(&prog)?
        };
        // Standalone modules still need a realm initialized as a Script
        // would initialize it, but their bindings live in a private scope.
        let bootstrap = if module_goal {
            let empty=jx_ir::frontend::parse_script_only("")?;
            Some(BytecodeLowerer::lower_program(&empty)?.module)
        } else {None};
        jx_ir::vm::verify_module(&lowered.module).map_err(|e|format!("bytecode verify: {e:?}"))?;
        let mut vm = jx_ir::vm::interpreter::Interpreter::new();
        // `Function.prototype.toString` (ES §20.2.4.6 [[SourceText]]): the
        // exact source text the front end recorded for each lowered function,
        // in `fid` order. Set before any execution — native or VM — so every
        // tier answers the same text. Entries are validated against the
        // `BytecodeFunction` they describe, so a later arena swap can only
        // fall back to the NativeFunction form, never answer with another
        // function's text.
        //
        // A module entry is NOT installed at fid 0: `run_next_verified`
        // APPENDS it to the realm arena after the bootstrap Script has run, so
        // its texts are registered at that offset instead (see the module
        // branch below). Registering them here would fingerprint-mismatch and
        // fall back.
        if !module_goal {
            vm.eval_cache
                .set_fn_sources(&lowered.fn_sources, &lowered.module.functions);
        }
        #[cfg(feature="llvm-backend")]
        if !module_goal && allow_native_v2 &&
            (std::env::var("JX_SPP_NATIVE_FILL_PAIRS").ok().as_deref()==Some("1") ||
            std::env::var("JX_SPP_NATIVE_AFFINE").ok().as_deref()==Some("1")) {
            if let Ok(checker)=std::env::var("JX_M0_CHECKER_BIN") {
                vm.register_verified_fill_pairs_source(source,&prog,&lowered.module,&checker);
            }
        }
        // The rejection audit is the authority on whether a Promise is
        // still unhandled when the microtask queue drains, which decides the
        // process exit status (node exits 1 and names the reason). It must be
        // enabled before guest execution, so it is unconditional here;
        // `JX_VM_AUDIT_ASYNC=1` additionally prints the raw counter line.
        vm.enable_rejection_audit()?;
        // May the per-function native unit take this program? `Safe` (the
        // default) admits a handler-carrying unit **per function** when its hot
        // code is handler-free -- see `handler_class_admit` for the rule and for
        // the measurements behind it.
        #[cfg_attr(not(all(target_arch = "x86_64", target_os = "linux")), allow(unused_variables))]
        let admit = match granular {
            Granular::Off => false,
            Granular::Always => true,
            Granular::Safe => handler_class_admit(&lowered.module),
        };
        if granular == Granular::Safe && trace {
            let bodies = lowered.module.functions.len();
            let handlers = lowered
                .module
                .functions
                .iter()
                .filter(|f| !f.handlers.is_empty())
                .count();
            if !admit {
                eprintln!(
                    "JX-GRANULAR-SKIP: {handlers}/{bodies} bodies carry an exception handler \
                     table and the unit is not admitted per function (a handler body owns a hot \
                     region, or no handler-free body is hot); the interpreter answers it \
                     (JX_GRANULAR_FALLBACK=1 forces per-function native)"
                );
            } else if handlers > 0 {
                eprintln!(
                    "JX-GRANULAR-ADMIT: handler-carrying unit admitted per function: \
                     {handlers}/{bodies} bodies own a handler table and none of them owns a hot \
                     region, so the handler-free bodies and the cold handler bodies compile \
                     natively; the admission cost model may still decline the unit \
                     (JX-ADMISSION-COST)"
                );
            }
        }
        // Whole-pipeline cost admission (BASELINE F7). Tier-1 does not lower
        // every bytecode operation: the ones it has no lane for are delegated to
        // the JX-VM through the runtime-handler park, which costs 77–88 µs
        // against the ~1 µs the same operation costs in the VM's own dispatch
        // (measured on property churn). A body that delegates a noticeable share
        // of its operations is therefore 12–15× SLOWER natively than as verified
        // bytecode, so it is not admitted at all: it runs on the JX-VM, which is
        // the correctness floor and, for this class of body, the faster path.
        // Declining is fail-closed — it can never produce a different answer.
        //
        // Deciding here (before `CompiledUnit::compile`) rather than at call time
        // is what makes it sound: a *declined function* is safe (its calls go to
        // the VM), but a *declined entry* cannot be handed back mid-run, because
        // `finish_native`'s `ST_DECLINE` replay is only sound before an
        // observable effect.
        // `JX_NATIVE_ADMISSION_COST=0` restores the old always-admit path.
        // A second, independent rule follows it for the guard-dependent
        // string class the first one cannot see (a lane that exists but parks
        // at run time — see the section above this function);
        // `JX_NATIVE_PROP_DECLINE=0` restores this rule's old always-admit
        // path on its own.
        // The cost model is a property of the **code**, not of the switch that
        // admits a program to per-function native, so a handler-free program is
        // measured under `Granular::Safe` (the default) and under an explicit
        // force (`JX_GRANULAR_FALLBACK=1` → `Granular::Always`) alike — see the
        // scope note below for the handler-table class.
        //
        // This was measured, not assumed. `JX_GRANULAR_FALLBACK=1` used to
        // bypass both rules, so turning per-function native on *also*
        // re-admitted the twelve corpus programs the model exists to protect:
        // `bench/jx/perf_obj_add_churn.js` 3.395 s → 11.039 s (**3.25×**),
        // `bench/mandelbrot.js` 108.31 s → 141.59 s (+31 %),
        // `bench/strings.js` +30 % (69-program handler-class lane, 2026-12-27).
        // A body that would delegate a measured share of its operations to the
        // JX-VM is answered by the verified bytecode, which is both the
        // correctness floor and, for that class, the faster path.
        // `JX_NATIVE_ADMISSION_COST=0` (and `JX_NATIVE_PROP_DECLINE=0` for the
        // second rule) remains the escape hatch that restores the historical
        // always-admit force, byte for byte.
        //
        // ## Scope: which programs the model may decide under the force
        //
        // A **handler-free** program: the model runs for it under the force
        // too. That is the whole measured point of this change — the twelve
        // corpus programs the model protects are handler-free
        // (`bench/mandelbrot.js`, `bench/strings.js`, `bench/string_microbench.js`,
        // `bench/jx/perf_obj_add_churn.js`, `bench/jx/perf_set_descriptor_churn.js`,
        // …), and the force used to re-admit them: `perf_obj_add_churn`
        // 3.395 s → 11.039 s (**3.25×**), `mandelbrot` 108.31 s → 141.59 s
        // (+31 %), `strings` +30 % (69-program lane, 2026-12-27).
        //
        // A **handler-table** program: the force keeps its documented meaning —
        // compile it anyway — because that is what the engine's own suites pin
        // (`tests/baseline_throw.rs`: "a test that accepted a *decline* would
        // not pin the fix"; `tests/bound_method_receiver.rs`;
        // `tests/parkchurn_fast.rs`, all of which assert `JX-TIER: tier1` under
        // `JX_GRANULAR_FALLBACK=1`), and because the model cannot see that class
        // anyway: `bench/jx/micro/trycatch.js` charges `0/568 = 0‰` string
        // operations and no `parks_on_the_vm` opcode, so running the model for
        // it changes nothing. Measured: applying the model to the handler class
        // too demotes `tests/diff/bound_receiver_diff.js` (187‰ in `churn`) and
        // fails `bound_method_receiver` (2 names).
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        let handler_class = lowered.module.functions.iter().any(|f| !f.handlers.is_empty());
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        let model_decides = granular == Granular::Safe || !handler_class;
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        let park_profile = if admit && model_decides && bootstrap.is_none() {
            let profile = worst_park_profile(&lowered.module);
            // The evidence, always: every admitted *and* declined unit's worst
            // hot region, so a change of tier for a program is explainable
            // from the trace alone.
            if trace {
                if let Some(p) = &profile {
                    eprintln!(
                        "JX-ADMISSION-PARK-PROFILE: function `{}` hot region = {} of {} blocks, \
                         {}/{} loop-weighted guard-dependent string operations = {}\u{2030} \
                         (threshold {}\u{2030})",
                        p.name, p.loop_blocks, p.blocks, p.park_ops, p.loop_ops,
                        p.share_permille, prop_share_threshold()
                    );
                }
            }
            profile
        } else {
            None
        };
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        let admission_declined = if admit && model_decides && bootstrap.is_none() {
            // Two independent measured rules, both fail-closed. The first is
            // the baseline's delegated-operation share (an opcode with no
            // native lane); the second is the driver's guard-dependent string
            // share (a lane that exists but parks at run time — see the
            // section above `run_vm_tier_source`). Either one declining means
            // the verified bytecode answers the program.
            //
            // A third rule for the abrupt-completion class was measured and
            // withdrawn — see the section above `PROP_SHARE_ENV` for the
            // numbers and for the two test suites that pin the opposite
            // contract.
            match jx_ir::backend::baseline::decline_to_vm(&lowered.module) {
                Some(est) => {
                    if trace {
                        eprintln!(
                            "JX-ADMISSION-COST: declining native admission (function `{}` \
                             delegates {}/{} loop-weighted operations to the JX-VM = {}\u{2030}, \
                             over the {}\u{2030} threshold): the verified bytecode runs on the JX-VM",
                            est.name,
                            est.weighted_parks,
                            est.weighted_ops,
                            est.share_permille,
                            jx_ir::backend::baseline::admission_share_permille()
                        );
                    }
                    Some(AdmissionDecline::ParkShare(est))
                }
                None => prop_decline(park_profile.as_ref()).map(|p| {
                    if trace {
                        eprintln!(
                            "JX-ADMISSION-PARK-CLASS: declining native admission (function `{}` \
                             runs {}/{} loop-weighted guard-dependent string operations in its \
                             hot region = {}\u{2030}, over the {}\u{2030} threshold): the verified \
                             bytecode runs on the JX-VM",
                            p.name, p.park_ops, p.loop_ops, p.share_permille,
                            prop_share_threshold()
                        );
                    }
                    AdmissionDecline::ParkClass(p)
                }),
            }
        } else {
            None
        };
        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
        let admission_declined: Option<()> = None;
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        let tier1 = {
            // The cost model may have refused the program (see
            // `JX-ADMISSION-COST`); a refused program is never compiled.
            let admit = admit && admission_declined.is_none();
            let tier1 = if bootstrap.is_none() && (admit || tier1_enabled()) {
                // A *forced* (granular-fallback) Tier-1 compile is an
                // optimisation of the VM run below, never a precondition for
                // it: when the unit cannot even be built — an unmappable
                // executable page, a target the emitter refuses — the plain
                // verified-bytecode VM answers exactly as it did before this
                // path existed. An explicit `JX_BASELINE_NATIVE=1` keeps its
                // historical contract and still reports the compile failure.
                match jx_ir::backend::baseline::CompiledUnit::compile(&lowered.module) {
                    Ok(mut unit) => {
                        if trace { eprintln!("JX-TIER-ENTER: tier1"); }
                        // The runtime admission latch is the *driver's* policy:
                        // the library keeps every lowerable body native unless
                        // the workload owner asks for the whole-pipeline cost
                        // rule (`JX_NATIVE_DEMOTE=0` turns it off).
                        if jx_ir::backend::baseline::demote_enabled() {
                            unit.enable_demote_latch();
                        }
                        // A guest error is the answer the VM would give, and
                        // `backend::baseline` already replays its own
                        // *pre-effect* declines internally (`finish_native`'s
                        // `ST_DECLINE` arm re-runs the verified module on a
                        // fresh interpreter). The driver must not replay: a
                        // native body's `print` reaches stdout without setting
                        // `Interpreter::printed`, so "nothing was observable"
                        // cannot be decided here, and a replay after output
                        // would print it twice.
                        let outcome = unit.run_program(&mut vm);
                        if trace {
                            // The granularity evidence: a unit that compiled
                            // most functions and left the rest to the VM at
                            // call time, with `vm_op_calls` counting the
                            // individual operations the JX-VM answered inside
                            // native bodies.
                            let s = unit.stats();
                            eprintln!(
                                "JX-GRANULAR-STATS: functions_compiled={} functions_declined={} \
                                 vm_op_calls={} helper_calls={} native_calls={} code_bytes={} \
                                 demoted={}",
                                s.functions_compiled, s.functions_declined, s.vm_op_calls,
                                s.helper_calls, s.native_calls, s.code_bytes,
                                jx_ir::backend::baseline::demoted_functions()
                            );
                        }
                        Some(outcome?)
                    }
                    Err(e) if admit && !tier1_enabled() => {
                        if trace { eprintln!("JX-GRANULAR-DECLINED: tier1 compile: {e}"); }
                        None
                    }
                    Err(e) => return Err(e),
                }
            } else {
                None
            };
            tier1
        };
        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
        let tier1 = None;
        // Tier-2 (JX_TIER2, default off): a silenced warmup probe reads the
        // VM's own feedback, the classifier admits only hot functions with a
        // provable specialization, and the Tier-1 emitter runs them. Any miss
        // declines to the path below, which is therefore the fallback — a VM
        // run through Tier-2 is never reported as a Tier-2 result.
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        let tier2 = if bootstrap.is_none()
            && tier1.is_none()
            && admission_declined.is_none()
            && tier2_enabled()
        {
            match jx_ir::backend::tier2::run_program(&lowered.module,&mut vm,trace)? {
                Some((value, _stats)) => Some(value),
                None => None,
            }
        } else {
            None
        };
        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
        let tier2 = None;
        let (v,route) = if let Some(value) = tier1 {
            (value, "tier1")
        } else if admission_declined.is_some() {
            // The admission cost model refused native for this program (see
            // `JX-ADMISSION-COST` above). Verified bytecode on the JX-VM is the
            // answer the engine guarantees; it is also 12–15× faster than a
            // native body that would park per delegated operation. Nothing
            // native has run at this point, so there is nothing to replay.
            if trace{eprintln!("JX-TIER-ENTER: vm");}
            let value=match vm.run(&lowered.module){
                Ok(v)=>v,
                Err(e)=>{if trace&&vm.uncaught.is_some(){
                    eprintln!("JX-MODULE-ERROR: runtime");
                    if let Some(name)=vm.uncaught_global_constructor(){eprintln!("JX-UNCAUGHT-CONSTRUCTOR: {name}");}
                }return Err(e);}
            };
            (value,"vm")
        } else if let Some(value)=tier2 {
            (value, "tier2")
        } else if let Some(bootstrap)=bootstrap {
            if trace{eprintln!("JX-TIER-ENTER: vm");}
            vm.run(&bootstrap)?;
            vm.uncaught=None;
            // `Function.prototype.toString` for the module unit: its functions
            // are APPENDED at the current arena length by `run_next_verified`
            // (see `vm::interpreter::run_next_with_env`), so register the
            // texts at exactly that offset — and fingerprint them against the
            // merged arena the install will build, so a mismatch can only
            // fall back.
            if let Some(base)=vm.module.clone(){
                let offset=base.functions.len();
                let merged=jx_ir::vm::eval::merge_module(&base,&lowered.module,offset);
                vm.eval_cache
                    .extend_fn_sources(offset,&lowered.fn_sources,&merged.functions);
            }
            let value=match vm.run_next_verified(&lowered.module){
                Ok(v)=>v,
                Err(e)=>{if trace&&vm.uncaught.is_some(){
                    eprintln!("JX-MODULE-ERROR: runtime");
                    if let Some(name)=vm.uncaught_global_constructor(){eprintln!("JX-UNCAUGHT-CONSTRUCTOR: {name}");}
                }return Err(e);}
            };
            (value,"vm")
        }else{
            // This is the SAME Metal/native dispatcher used by production
            // JX-VM fallback; VM-only and strict tier-audit modes never
            // invoke native compilation.
            let (value,selected)=match jx_ir::backend::metal_dispatch::dispatch_verified_bytecode_v2(
                &lowered.module,&mut vm,allow_native_v2
            ) {
                Ok(done)=>done,
                Err(err)=>{
                    // A genuine guest Test262Error instance is often not an
                    // intrinsic Error subclass: its prototype belongs to the
                    // harness-defined Test262Error constructor. Preserve the
                    // thrown value and exit status, but report its VERIFIED
                    // global constructor type in the CLI diagnostic, just as
                    // module execution reports uncaught guest constructors.
                    // This is NOT an assertion shortcut: the constructor is
                    // verified by prototype identity, its own prototype
                    // constructor slot and the exact global binding.
                    if let Some(name)=vm.uncaught_global_constructor(){
                        if name=="Test262Error"{
                            return Err(qualify_uncaught(&name,&err));
                        }
                    }
                    return Err(err);
                }
            };
            let chosen=match selected {
                jx_ir::backend::metal_dispatch::VerifiedBytecodeTier::MetalV2=>"compiled",
                jx_ir::backend::metal_dispatch::VerifiedBytecodeTier::Vm=>"vm",
            };
            if trace{eprintln!("JX-TIER-ENTER: {chosen}");}
            (value,chosen)
        };
        emit_vm_async_audit(&vm);
        if echo && !module_goal && !vm.printed && echo_completion_allowed(&vm,&v){
            println!("{}",vm.format_completion(&v));
        }
        if let Some(msg)=unhandled_rejection_exit(&mut vm){ return Err(msg); }
        Ok(route)
    };
    std::thread::scope(|scope| {
        let handle = std::thread::Builder::new()
            .stack_size(512 * 1024 * 1024)
            .spawn_scoped(scope, run)
            .map_err(|e| format!("could not spawn vm interpreter thread: {e}"))?;
        match handle.join() {
            Ok(r) => r,
            Err(payload) => Err(thread_panic_message(payload)),
        }
    })
}

/// `JX_VM_AUDIT_ASYNC=1` prints the raw counter line. The counters themselves
/// are collected on every run because they decide the exit status (see
/// [`unhandled_rejection_exit`]); the switch now only chooses whether the
/// diagnostic line is echoed, exactly as it always chose whether the audit
/// existed at all.
fn emit_vm_async_audit(vm:&jx_ir::vm::interpreter::Interpreter){
    if std::env::var_os("JX_VM_AUDIT_ASYNC").is_none(){ return; }
    if let Some(a)=vm.async_audit_snapshot(){
        eprintln!("JX-ASYNC-AUDIT: unhandled={} runnable={} waiters={} active={} frames={} root_awaiting={}",
            a.unhandled_rejections,a.runnable_jobs,a.pending_reactions,u8::from(a.active_job),a.active_frames,u8::from(a.root_awaiting));
    }
}

/// The end-of-run unhandled-rejection report, or `None` when every rejection
/// was observed.
///
/// node reports each Promise still unhandled when the microtask queue drains,
/// prints the reason on stderr and exits 1 (v22 default
/// `--unhandled-rejections=throw`); jx used to print nothing and exit 0, so
/// every harness that reads the exit status saw a success. The report is
/// one line per rejection — `Error: X` for an Error, the rendered value
/// otherwise — under one header naming what happened; node's extra source
/// excerpt, stack frames and `Node.js v22…` banner are not reproduced (jx does
/// not carry a source position for a rejected value).
///
/// The COUNT comes from the interpreter's relocation-aware rejection audit,
/// so a handled rejection can never be reported. The REASONS are best effort:
/// a rejection recorded before a moving collection no longer names a live
/// object and is dropped rather than guessed (`ops_async`'s ledger), in which
/// case the header carries the count instead.
///
/// `JX_UNHANDLED_REJECTION_EXIT=0` restores the old always-exit-0 behaviour for
/// a harness that wants it.
fn unhandled_rejection_exit(vm:&mut jx_ir::vm::interpreter::Interpreter)->Option<String>{
    // `async_audit_snapshot` counts the reactions parked on every live promise,
    // i.e. it walks the heap, and this runs for every program. A program that
    // never rejected anything cannot have an unhandled rejection, so the walk
    // is skipped for it (every kernel, and almost every real program).
    if !vm.any_rejection_observed() { return None; }
    let unhandled=vm.async_audit_snapshot()?.unhandled_rejections;
    if unhandled==0 { return None; }
    if std::env::var("JX_UNHANDLED_REJECTION_EXIT").is_ok_and(|v| v=="0"||v=="off"||v=="false"){
        return None;
    }
    let reasons=vm.take_unhandled_rejection_reasons();
    let mut message=String::from("unhandled promise rejection");
    if reasons.is_empty(){
        message.push_str(&format!(" ({unhandled})"));
    }else{
        for reason in reasons{ message.push('\n'); message.push_str(&reason); }
    }
    Some(message)
}

/// The driver's uncaught-exception line for a thrown value the VM verified is
/// an instance of the guest constructor `name` (the test262 harness's
/// `Test262Error`).
///
/// `Interpreter::uncaught_err` already recovers the type whenever it can, so
/// prefixing the constructor unconditionally duplicated it: every `*/name.js`
/// and `*/length.js` failure in the audit read
/// `Test262Error: Test262Error: <assertion>`, and a throw whose object carried
/// its own `name` read `Test262Error: MyErr: <assertion>`. node prints the
/// `name: message` pair once. So:
///
///   * a diagnostic that already starts with `name:` is passed through;
///   * the render's UNNAMED fallback `Error: uncaught exception[: …]` is
///     relabelled with `name` — its generic `Error` label says nothing about
///     the verified type, and relabelling also restores the type for a
///     `Test262Error` thrown with no message, which the render reports as a
///     bare `Error: uncaught exception:`;
///   * anything else is prefixed once, as before.
///
/// FORMAT only: which value is thrown, and whether a program errors, are
/// unchanged.
fn qualify_uncaught(name: &str, rendered: &str) -> String {
    if rendered.strip_prefix(name).is_some_and(|rest| rest.starts_with(':')) {
        return rendered.to_string();
    }
    if let Some(rest) = rendered.strip_prefix("Error: uncaught exception") {
        return format!("{name}{rest}");
    }
    format!("{name}: {rendered}")
}

/// The message of a panicked interpreter thread.
///
/// `join`'s error carries the payload the panic hook formatted — usually the
/// `panic!` text. Replacing it with a fixed string (the previous
/// `Err(_) => "vm interpreter thread panicked"`) made every possible panic
/// report the same line, hiding the only detail a failing run has. The
/// payload only ever reaches the driver's own `jx: …` stderr line, and only
/// after the thread has already panicked.
fn thread_panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    let detail = payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string panic payload".to_string());
    format!("vm interpreter thread panicked: {detail}")
}

fn trace_tier(tier: &str, trace:bool) {
    if trace { eprintln!("JX-TIER: {tier}"); }
}

/// `JX_TRACE_TIER=1` (or the alias `JX_TIER_TRACE=1`) asks for the tier
/// trace. Anything else — including an explicit `--tier=…` — stays silent, so
/// a script's stderr matches node's (empty) stderr.
fn tier_trace_enabled() -> bool {
    let on = |k: &str| {
        std::env::var(k).is_ok_and(|v| !(v.is_empty() || v == "0" || v == "off" || v == "false"))
    };
    on("JX_TRACE_TIER") || on("JX_TIER_TRACE")
}

/// Whether the host may echo a Script completion value to stdout.
///
/// node prints NOTHING for a script whose value is discarded, so the echo is
/// suppressed for every NON-primitive completion: an object/array/function/
/// Promise completion used to be dumped through `format_completion`, which is
/// how a discarded `(async function(){…})();` printed the promise's internal
/// slots to stdout.
///
/// A PRIMITIVE completion keeps the historical scalar echo (`21*2;` answers
/// `42`). That is a deliberate, documented divergence from node: ~35 test
/// files in this repo drive programs whose only output is a scalar completion
/// value, so removing it wholesale would erase the behavioural coverage those
/// tests provide. `JX_ECHO_COMPLETION` overrides both directions:
///
///   * `JX_ECHO_COMPLETION=0` (or `off`/`false`/empty) — never echo (exactly
///     node's behaviour for every program).
///   * `JX_ECHO_COMPLETION=1` (or `on`/`true`/`all`) — echo every defined
///     completion, containers included (the pre-2026-12-24 behaviour).
///   * unset — echo primitives only.
fn echo_completion_allowed(
    vm: &jx_ir::vm::interpreter::Interpreter,
    v: &jx_ir::reference::interpreter::Value,
) -> bool {
    use jx_ir::reference::interpreter::Value as V;
    match std::env::var("JX_ECHO_COMPLETION").ok() {
        Some(v) if v.is_empty() || v == "0" || v == "off" || v == "false" => false,
        Some(_) => !matches!(v, V::Undefined),
        None => {
            matches!(
                v,
                V::Int(_)
                    | V::Float(_)
                    | V::Number(_)
                    | V::String(_)
                    | V::Utf16String(_)
                    | V::Bool(_)
                    | V::Null
                    | V::Symbol(_)
            // A BigInt is heap-backed (a "BigInt"-shaped object) but prints
            // as the primitive `10n`, so it echoes like one.
            ) || jx_ir::vm::helpers::bigint_digits(&vm.heap, v).is_some()
        }
    }
}

fn vm_selected(
    source:&str,echo:bool,module_goal:bool,trace:bool,
    allow_native_v2:bool,
)->Result<(),String>{
    let chosen=run_vm_tier(source,echo,module_goal,trace,allow_native_v2)
        .map_err(|e|format!("vm: {e}"))?;
    trace_tier(chosen,trace);
    Ok(())
}

/// The granular lane: the same verified bytecode, but each function compiled
/// on its own, so a function (or a single operation) the native lowering cannot
/// prove is answered by the JX-VM *in place* while every other function keeps
/// running native.
///
/// This is the fallback a whole-program native decline takes. It is only ever
/// reached after the whole-program path has refused *before guest entry*
/// (`native_declined`'s contract), so nothing is replayed.
fn vm_selected_granular(
    source:&str,echo:bool,module_goal:bool,trace:bool,
    allow_native_v2:bool,
)->Result<(),String>{
    let chosen=run_vm_tier_source(source,echo,module_goal,trace,allow_native_v2,granular_policy())
        .map_err(|e|format!("vm: {e}"))?;
    trace_tier(chosen,trace);
    Ok(())
}

/// Compile both units before guest execution; run the Script prelude and
/// dependency-free Module in one verified VM realm, not concatenated source.
fn vm_selected_script_import(program:&jx_ir::frontend::ast::Program,path:&std::path::Path,trace:bool)->Result<(),String>{
    use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
    let script=BytecodeLowerer::lower_program(program)?.module;
    let run=||->Result<(),String>{
        let mut vm=jx_ir::vm::interpreter::Interpreter::new();
        // The rejection audit is the authority on whether a Promise is
        // still unhandled when the microtask queue drains, which decides the
        // process exit status (node exits 1 and names the reason). It must be
        // enabled before guest execution, so it is unconditional here;
        // `JX_VM_AUDIT_ASYNC=1` additionally prints the raw counter line.
        vm.enable_rejection_audit()?;
        if trace{eprintln!("JX-TIER-ENTER: vm");}
        let v=vm.run_script_with_imports(&script,path)?;
        emit_vm_async_audit(&vm);
        if !vm.printed&&echo_completion_allowed(&vm,&v){
            println!("{}",vm.format_completion(&v));
        }
        if let Some(msg)=unhandled_rejection_exit(&mut vm){ return Err(msg); }
        Ok(())
    };
    std::thread::scope(|scope|{
        let h=std::thread::Builder::new().stack_size(512*1024*1024).spawn_scoped(scope,run).map_err(|e|format!("could not spawn vm interpreter thread: {e}"))?;
        h.join().map_err(thread_panic_message)?
    })?;
    trace_tier("vm",trace);
    Ok(())
}

fn vm_selected_graph(prelude:&str,program:&jx_ir::frontend::ast::Program,path:&std::path::Path,trace:bool)->Result<(),String>{
    use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
    let script=jx_ir::frontend::parse_script_only(prelude)?;
    let bootstrap=BytecodeLowerer::lower_program(&script)?.module;
    let (mut registry,root)=match jx_ir::vm::modules::load_source_graph(path,program){
        Ok(graph)=>graph,
        Err(e)=>{
            if trace&&matches!(&e,jx_ir::vm::modules::GraphLoadError::ResolutionSyntax(_)){
                eprintln!("JX-MODULE-ERROR: resolution SyntaxError");
            }
            return Err(e.to_string());
        }
    };
    let run=move || ->Result<(),String>{
        let mut vm=jx_ir::vm::interpreter::Interpreter::new();
        // The rejection audit is the authority on whether a Promise is
        // still unhandled when the microtask queue drains, which decides the
        // process exit status (node exits 1 and names the reason). It must be
        // enabled before guest execution, so it is unconditional here;
        // `JX_VM_AUDIT_ASYNC=1` additionally prints the raw counter line.
        vm.enable_rejection_audit()?;
        if trace{eprintln!("JX-TIER-ENTER: vm");}
        vm.run(&bootstrap)?;
        vm.uncaught=None;
        if let Err(e)=vm.run_linked_modules(&mut registry,root){
            if trace&&vm.uncaught.is_some(){
                    eprintln!("JX-MODULE-ERROR: runtime");
                    if let Some(name)=vm.uncaught_global_constructor(){eprintln!("JX-UNCAUGHT-CONSTRUCTOR: {name}");}
                }
            return Err(e);
        }
        emit_vm_async_audit(&vm);
        if let Some(msg)=unhandled_rejection_exit(&mut vm){ return Err(msg); }
        Ok(())
    };
    std::thread::scope(|scope|{
        let h=std::thread::Builder::new().stack_size(512*1024*1024).spawn_scoped(scope,run).map_err(|e|format!("could not spawn vm interpreter thread: {e}"))?;
        h.join().map_err(thread_panic_message)?
    })?;
    trace_tier("vm",trace);
    Ok(())
}

fn vm_selected_with_prelude(prelude: &str, program: &jx_ir::frontend::ast::Program, trace: bool) -> Result<(),String> {
    use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
    let script = jx_ir::frontend::parse_script_only(prelude)?;
    let first = BytecodeLowerer::lower_program(&script)?.module;
    let second = BytecodeLowerer::lower_isolated_module(program)?.module;
    let run = || -> Result<(),String> {
        let mut vm = jx_ir::vm::interpreter::Interpreter::new();
        // The rejection audit is the authority on whether a Promise is
        // still unhandled when the microtask queue drains, which decides the
        // process exit status (node exits 1 and names the reason). It must be
        // enabled before guest execution, so it is unconditional here;
        // `JX_VM_AUDIT_ASYNC=1` additionally prints the raw counter line.
        vm.enable_rejection_audit()?;
        if trace { eprintln!("JX-TIER-ENTER: vm"); }
        vm.run(&first)?;
        vm.uncaught=None;
        if let Err(e)=vm.run_next_verified(&second){
            if trace&&vm.uncaught.is_some(){
                    eprintln!("JX-MODULE-ERROR: runtime");
                    if let Some(name)=vm.uncaught_global_constructor(){eprintln!("JX-UNCAUGHT-CONSTRUCTOR: {name}");}
                }
            return Err(e);
        }
        emit_vm_async_audit(&vm);
        if let Some(msg)=unhandled_rejection_exit(&mut vm){ return Err(msg); }
        Ok(())
    };
    std::thread::scope(|scope| {
        let h = std::thread::Builder::new().stack_size(512*1024*1024).spawn_scoped(scope,run).map_err(|e|format!("could not spawn vm interpreter thread: {e}"))?;
        h.join().map_err(thread_panic_message)?
    })?;
    trace_tier("vm",trace);
    Ok(())
}

/// Fallback is safe only before a guest instruction has executed.
/// In particular, do not replay a native side exit from script entry.
///
/// ## Granular decline (BASELINE F7 / `JX_GRANULAR_FALLBACK`)
///
/// A whole-program native decline used to mean the *whole program* ran on the
/// interpreter: one unprovable element read (a property read through a
/// provably nullish receiver, say) cost every other function its native code.
/// That is a granularity bug, not a soundness requirement — the refusal itself
/// is right, but it is a refusal of *one function* (or of *one operation*).
///
/// So the fallback now lands on the granular per-function native path: the
/// verified bytecode is compiled function by function, a function the emitter
/// refuses is executed by the JX-VM at call time, and an operation the emitter
/// does not inline is executed by the JX-VM on the live frame. Nothing is
/// admitted that the verifier did not accept, and every declined unit is
/// answered by the VM itself — the same answers, with the rest of the program
/// still native.
///
/// The default policy is [`Granular::Safe`]: the fallback is taken only for a
/// program whose verified bytecode carries no exception handler table, because
/// unwinding is the path the per-function native unit hands back to the JX-VM
/// per operation and the one where the regression list measured divergence.
/// `JX_GRANULAR_FALLBACK=1` forces it everywhere; `=0` restores the interpreter
/// fallback byte for byte.
fn native_declined(tier:CliTier,source:&str,why:String,trace:bool)->Result<(),String>{
    if matches!(tier,CliTier::MetalOnly|CliTier::LegacyNativeOnly){return Err(why);}
    if trace{eprintln!("JX-NATIVE-DECLINED: {why}");}
    // The decline reason is an INTERNAL lowering diagnostic: it names a
    // compiler stage and its refusal. When the fallback itself fails, the
    // guest-visible message must be the VM's own error only — otherwise an
    // ordinary uncaught guest exception reads
    // `jx: native: legacy native lowering declined before entry: … | vm:
    // Error: qm`, i.e. it advertises a path the program never asked for and
    // differs from `--tier=vm-only`. The reason stays available under
    // `JX_TRACE_TIER=1` (the two trace lines above) and unchanged for the
    // native-only tiers, where the refusal IS the answer.
    if granular_policy() != Granular::Off {
        if trace{eprintln!("JX-GRANULAR-FALLBACK: {why} -> per-function native (verified bytecode)");}
        return vm_selected_granular(source,true,false,trace,tier==CliTier::Hybrid);
    }
    vm_selected(source,true,false,trace,tier==CliTier::Hybrid)
}

/// The dispatcher's entry func_id.
///
/// `llvm_entry` registers the admitted entry view under this id and the
/// receiver refuses any record that names another, so the aligned receiver's
/// module must carry the same number as its entry index. Mirrored here (the
/// constant is private to `llvm_entry`) with the same value it has there.
#[cfg(feature = "llvm-backend")]
const METAL_ENTRY_FUNC_ID: u32 = 1;

/// What one Metal entry attempt produced.
///
/// `Declined` carries the reason so the caller can tell a guarded-admission
/// candidate (an unproven checked integer op, which the aligned receiver can
/// make admissible) from every other refusal, which must keep today's
/// behaviour exactly.
#[cfg(feature="llvm-backend")]
#[derive(Debug, Clone)]
enum MetalOutcome {
    /// The native image ran and returned, with its transfer verdict.
    Entered(
        jx_ir::reference::interpreter::Value,
        jx_ir::backend::metal_dispatch::TransferVerdict,
    ),
    /// The unit declined, for this reason.
    Declined(String),
}

/// The native completion word, re-tagged for the host's echo.
///
/// A native unit whose return slot carries a boolean answers the word the
/// `WIRE_BOOL` contract pins to `{0,1}` — the word the bridge proved before it
/// widened it into the `I64` scalar ABI, because that ABI carries `I64` and
/// `F64` only. A host that read such a word as an integer would print `1`
/// where node prints `true`, so the driver re-tags it here, for exactly the
/// two program shapes [`llvm_entry::entry_output_is_bool`] names and for
/// nothing else: a program that shape does not describe keeps the integer
/// reading it always had.
///
/// The soundness rule is the wire contract's, and it is the whole point of
/// taking the shape from the lowering rather than from the word: the word is
/// *proven* `0`/`1` before it is widened, so only the two words that can
/// arrive are mapped. Anything else — a miscompiled image, a signature that
/// drifted, a value no proof pinned — is **refused**, never coerced into a
/// boolean the program did not compute. Refusing here declines the unit, and
/// the JX-VM (always correct) answers instead.
#[cfg(feature="llvm-backend")]
fn native_bool_completion(
    value:jx_ir::reference::interpreter::Value,
    lp:&jx_ir::lower::ast_to_ssa::LoweredProgram,
)->Result<jx_ir::reference::interpreter::Value,String>{
    use jx_ir::reference::interpreter::Value;
    if !llvm_entry::entry_output_is_bool(lp){return Ok(value);}
    match value {
        Value::Int(0)=>Ok(Value::Bool(false)),
        Value::Int(1)=>Ok(Value::Bool(true)),
        other=>Err(format!(
            "Metal scalar bridge: a boolean completion arrived as {other:?}, not the proven 0/1; falling back to JX-VM bytecode"
        )),
    }
}

/// The native completion word, resolved for the host's echo when it is an
/// **interned string identity** (the string wire form, `StrWire`).
///
/// A JS string has no scalar machine encoding, so an admitted string
/// own-data slot carries the program's *identity* for the string rather than
/// its payload, and the entry returns that identity word through the `I64`
/// scalar ABI. A host that read it as an integer would print `0` where node
/// prints `hi`, so the driver resolves it here for exactly the one program
/// shape [`llvm_entry::entry_output_is_string`] names — the program whose
/// entire output is one `print(<string>)` — and for nothing else.
///
/// The resolution is a table lookup and nothing more: the table is
/// [`llvm_entry::string_identity_contents`], the same *pure* function of the
/// lowering the bridge interned through while lowering, so the token the
/// bridge minted and the string the host prints cannot drift apart. A word
/// the table does not name is **refused**, never coerced into a string: a
/// unit whose return word is not an admitted identity declines here and the
/// JX-VM — which materialises real strings — answers instead.
#[cfg(feature="llvm-backend")]
fn native_string_completion(
    value:jx_ir::reference::interpreter::Value,
    lp:&jx_ir::lower::ast_to_ssa::LoweredProgram,
)->Result<jx_ir::reference::interpreter::Value,String>{
    use jx_ir::reference::interpreter::Value;
    if !llvm_entry::entry_output_is_string(lp){return Ok(value);}
    match value {
        Value::Int(tok)=>{
            let table=llvm_entry::string_identity_contents(lp);
            let Some(s)=table.get(tok as usize) else {
                return Err(format!(
                    "Metal scalar bridge: a string completion arrived as identity {tok}, which this \
                     program's identity table does not name; falling back to JX-VM bytecode"
                ));
            };
            Ok(Value::String(s.clone().into()))
        }
        other=>Err(format!(
            "Metal scalar bridge: a string completion arrived as {other:?}, not an interned string \
             identity; falling back to JX-VM bytecode"
        )),
    }
}

/// Compile `lowered` through the LLVM Metal path and enter its native image.
///
/// `Err` is a hard refusal (a stack-safety rejection, a `--backend`
/// mismatch, or a decline under `--tier=metal-only`); `Ok(Declined)` is the
/// ordinary "this unit has no native path" answer, which the caller routes on.
#[cfg(feature="llvm-backend")]
fn metal_enter(
    lowered:&jx_ir::lower::ast_to_ssa::LoweredProgram,
    tier:CliTier,
    tier_trace:bool,
    backend:Option<jx_ir::backend::metal_dispatch::NativeBackend>,
)->Result<MetalOutcome,String>{
    match llvm_entry::prepare(lowered) {
        Ok(mut d)=>{
            // `--backend=` was published to `JX_BACKEND` before this point,
            // which is where `prepare`'s dispatcher resolved it — so the unit
            // that was just compiled is the one the flag asked for. Re-assert
            // the choice on the dispatcher itself (host capabilities, cache
            // admission world and ledger label all name it), and refuse
            // rather than execute a unit built by a backend the flag did not
            // select.
            if let Some(b)=backend {
                if d.backend()!=b {
                    return Err(format!(
                        "Metal realized the {} backend but --backend selected {}",
                        jx_ir::backend::metal_dispatch::backend_label(d.backend()),
                        jx_ir::backend::metal_dispatch::backend_label(b)
                    ));
                }
                d.set_backend(b);
            }
            if tier_trace{
                // The realized backend, never the default: a fixed
                // `llvm21-metal` here would name a backend that did not
                // build the code being entered.
                eprintln!("JX-BACKEND: {}", jx_ir::backend::metal_dispatch::backend_label(d.backend()));
                eprintln!("JX-TIER-ENTER: compiled");
            }
            let value=d.execute_native(1,&[])?;
            let value=native_bool_completion(value, lowered)?;
            Ok(MetalOutcome::Entered(value,jx_ir::backend::metal_dispatch::last_transfer_verdict()))
        }
        Err(e)=>{
            // A stack-safety rejection must never continue into the legacy
            // native tier. The caller routes it directly to verified VM
            // before any guest instruction executes (or strictly refuses).
            if e.contains("JX-METAL-STACK-DECLINED") { return Err(e); }
            Ok(MetalOutcome::Declined(e))
        }
    }
}

/// Enter the Metal path with an **aligned** receiver published when the
/// admitted view carries a guard this lowering can align.
///
/// The aligned receiver is a bytecode module built from the very
/// `PcssaFunctionView` the dispatcher compiles, so its instruction ids are the
/// ids the compiled image carries and the two can never drift. Publishing it
/// beside its `base_pc` is what makes `guarded_admission()` true: a checked
/// integer op the interval analysis cannot clear is then admitted with a
/// runtime guard instead of declining the whole unit, and that guard's
/// failure hands its continuation to the JX-VM at the exact PC the transfer
/// record names — where the VM re-executes the operation with full JavaScript
/// semantics, once.
///
/// The order matters and is the reason this is two passes. `guarded_admission()`
/// is consulted while the view is being built, and the transfer records are
/// built while the image is being compiled, and both need the resume PC and
/// the receiver published *before* those steps run. So:
///
/// 1. the ordinary entry, with nothing published — a unit that admits here
///    carries no guard, so there is nothing to align and this is the whole
///    story;
/// 2. only for a unit that declined because an integer overflow could not be
///    proven absent, a probe that publishes a resume PC (which is what makes
///    the guard admissible) and reads the view back out of the dispatcher;
/// 3. the aligned receiver is built from that view and the real entry runs
///    with it and its `base_pc` published, so every record the producer emits
///    names a PC the receiver can actually resume at.
///
/// A view the aligned lowering refuses publishes nothing new: the probe's
/// placeholder resume PC is cleared by a publishing scope that ends, so the
/// unit keeps the strict decline it always had. That is the whole safety
/// argument — a guard is only ever admitted beside a receiver that can resume
/// it truthfully.
#[cfg(feature="llvm-backend")]
fn metal_enter_aligned(
    lowered:&jx_ir::lower::ast_to_ssa::LoweredProgram,
    tier:CliTier,
    tier_trace:bool,
    backend:Option<jx_ir::backend::metal_dispatch::NativeBackend>,
    fallback:&jx_ir::vm::bytecode::BytecodeModule,
    vm:&mut jx_ir::vm::interpreter::Interpreter,
)->Result<Option<(jx_ir::reference::interpreter::Value,jx_ir::backend::metal_dispatch::TransferVerdict)>,String>{
    // ---- pass 1: today's path, exactly -----------------------------------
    match enter_with_receiver(fallback, None, lowered, tier, tier_trace, backend, vm)? {
        MetalOutcome::Entered(value, verdict) => return Ok(Some((value, verdict))),
        MetalOutcome::Declined(why) => {
            // Only an unproven integer overflow is a guarded-admission
            // candidate. Every other decline is today's outcome, unchanged —
            // including under `--tier=metal-only`, where a decline is the hard
            // error it always was.
            if !why.contains("i32 overflow not proven absent") {
                if tier==CliTier::MetalOnly{return Err(why);}
                if tier_trace{eprintln!("JX-METAL-DECLINED: {why}");}
                return Ok(None);
            }
            // ---- pass 2: the probe ---------------------------------------
            // A guard in a *companion* function can never transfer: the
            // receiver reconstructs only the entry function's frame, and the
            // producer builds records only for the entry's own blocks.
            // Engaging guarded admission beside such a guard would turn a
            // clean decline — the JX-VM answers, which is always correct —
            // into a runtime trap, which is strictly worse. So the unit keeps
            // its decline unless the entry is the program's only function.
            if lowered.functions.len() != 1 {
                if tier==CliTier::MetalOnly{return Err(why);}
                if tier_trace{eprintln!("JX-METAL-DECLINED: {why}");}
                return Ok(None);
            }
            // A published resume PC is what makes the guard admissible. No
            // receiver is published, so the probe's image carries no transfer
            // records at all — and it is discarded either way.
            jx_ir::backend::metal_dispatch::set_native_exit_resume_pc(
                jx_ir::lower::bytecode_to_pcssa::ALIGNED_BASE_PC,
            );
            let probe = llvm_entry::prepare(lowered);
            let view = probe
                .as_ref()
                .ok()
                .and_then(|d| d.pcssa_view(METAL_ENTRY_FUNC_ID))
                .cloned();
            drop(probe);
            let built = view
                .as_ref()
                .map(jx_ir::lower::bytecode_to_pcssa::build_aligned_receiver);
            if tier_trace {
                match built.as_ref() {
                    Some(Err(why)) => {
                        eprintln!("JX-ALIGNED-RECEIVER: declined ({why})")
                    }
                    None => eprintln!("JX-ALIGNED-RECEIVER: declined (the probe produced no view)"),
                    Some(Ok(_)) => {}
                }
            }
            let aligned = built.and_then(|r| r.ok());
            // ---- pass 3: the real entry ----------------------------------
            match aligned {
                Some(recv) => {
                    if tier_trace{
                        eprintln!(
                            "JX-ALIGNED-RECEIVER: {} guard(s), base_pc={:#x}, registers={}",
                            recv.guard_count, recv.base_pc, recv.register_count
                        );
                    }
                    match enter_with_receiver(
                        &recv.module, Some(recv.base_pc), lowered, tier, tier_trace, backend, vm,
                    )? {
                        MetalOutcome::Entered(value, verdict) => Ok(Some((value, verdict))),
                        MetalOutcome::Declined(why) => {
                            if tier==CliTier::MetalOnly{return Err(why);}
                            if tier_trace{eprintln!("JX-METAL-DECLINED: {why}");}
                            Ok(None)
                        }
                    }
                }
                None => {
                    // Clear the probe's placeholder. A guard admitted without a
                    // truthful PC is a wrong answer, so the unit must keep its
                    // strict decline — and a publishing scope that ends is what
                    // clears the thread-local.
                    let _ = jx_ir::backend::metal_dispatch::with_native_exit_receiver(
                        fallback,
                        vm,
                        |_vm| Ok::<(), String>(()),
                    );
                    if tier==CliTier::MetalOnly{return Err(why);}
                    if tier_trace{eprintln!("JX-METAL-DECLINED: {why}");}
                    Ok(None)
                }
            }
        }
    }
}

/// Compile and enter `lowered` with `module` published as the JX-VM receiver
/// and `base_pc` (when given) as the bytecode↔MSSA resume PC.
///
/// The verdict is read *inside* the publishing scope: the scope's own guard
/// clears it on the way out, so a caller that read it afterwards could only
/// ever see `None` and would print the status word as if it were the program's
/// answer.
#[cfg(feature="llvm-backend")]
fn enter_with_receiver(
    module:&jx_ir::vm::bytecode::BytecodeModule,
    base_pc:Option<u64>,
    lowered:&jx_ir::lower::ast_to_ssa::LoweredProgram,
    tier:CliTier,
    tier_trace:bool,
    backend:Option<jx_ir::backend::metal_dispatch::NativeBackend>,
    vm:&mut jx_ir::vm::interpreter::Interpreter,
)->Result<MetalOutcome,String>{
    let out = jx_ir::backend::metal_dispatch::with_native_exit_receiver(module, vm, |_vm| {
        if let Some(pc)=base_pc {
            jx_ir::backend::metal_dispatch::set_native_exit_resume_pc(pc);
        }
        let mut d = llvm_entry::prepare(lowered)?;
        if let Some(b)=backend {
            if d.backend()!=b {
                return Err(format!(
                    "Metal realized the {} backend but --backend selected {}",
                    jx_ir::backend::metal_dispatch::backend_label(d.backend()),
                    jx_ir::backend::metal_dispatch::backend_label(b)
                ));
            }
            d.set_backend(b);
        }
        if tier_trace{
            eprintln!("JX-BACKEND: {}", jx_ir::backend::metal_dispatch::backend_label(d.backend()));
            eprintln!("JX-TIER-ENTER: compiled");
        }
        let value = d.execute_native(METAL_ENTRY_FUNC_ID, &[])?;
        let value = native_bool_completion(value, lowered)?;
        // A string identity word, resolved through the program's identity
        // table — the same derivation the bridge interned through. A word the
        // table does not name is a refusal, which routes to the JX-VM.
        let value = native_string_completion(value, lowered)?;
        Ok::<_, String>((value, jx_ir::backend::metal_dispatch::last_transfer_verdict()))
    });
    match out {
        Ok((value, verdict)) => Ok(MetalOutcome::Entered(value, verdict)),
        Err(e)=>{
            if e.contains("JX-METAL-STACK-DECLINED") || e.contains("but --backend selected") {
                return Err(e);
            }
            Ok(MetalOutcome::Declined(e))
        }
    }
}
/// Parse a Script-goal program for the driver's execution paths (the legacy
/// lowerer at the top of `run`, and the JX-VM tier), tolerating a top-level
/// `return`.
///
/// The parser is deliberately strict: a `return` outside every function body is
/// an early SyntaxError in a Script (node v22 rejects it too) and
/// `frontend::parse` enforces that — this wrapper does NOT weaken it. But the
/// integration harnesses write snippets as a function body whose trailing
/// `return` hands back the program's result. Mirroring
/// `vm::source::parse_src` and `e2e::parse_program`, such a snippet is parsed
/// inside a throwaway function wrapper and the wrapper's body is spliced back
/// to program level: the identical statement list, whose explicit top-level
/// `Stmt::Return` the legacy lowerer (`AstLowerer::lower_program`) preserves as
/// `<main>`'s return — the completion value. A program without a top-level
/// `return` parses normally and is returned verbatim, so behaviour stays
/// byte-identical. Any other parse error is surfaced unchanged (fail-closed).
/// Whole-program native compile-time budget (AGENTS.md performance gate
/// "Compilation time").
///
/// The legacy T2 emitter's cost for one translation unit grows super-linearly
/// with the number of functions it carries: on the shipping full artifact a
/// generated unit of N tiny functions took 7.1 s at N = 1 000, 49 s at
/// N = 2 000 and 157 s at N = 3 000 through `--tier=legacy-native-only`, while
/// the same unit ran through the verified bytecode in 0.4 s / 1.4 s / 2.7 s
/// (linear). The per-function native unit is super-linear too (2.0 / 7.7 /
/// 17.8 s at the same sizes), so an over-budget unit is answered by the JX-VM,
/// the one path whose compile is linear -- the same trade the Metal admission
/// work budget makes.
///
/// This is a compile-time gate only: it can change the tier, never an answer.
/// Nothing has executed when it fires (no guest instruction has run), and the
/// verified bytecode is the correctness floor. Every program in `bench/` and
/// `tests/` is far below it -- the largest lowered unit is 7 functions / 736 IR
/// ops -- so no existing program changes tier; the budget exists to keep a large
/// translation unit from stalling the AOT compile for minutes.
///
/// `JX_NATIVE_COMPILE_BUDGET=<n>` overrides the function budget;
/// `JX_NATIVE_COMPILE_BUDGET=0` disables the gate (the historical unbounded
/// compile, for an A/B); `JX_TRACE_TIER=1` prints the decline.
const NATIVE_COMPILE_FUNCTION_BUDGET: usize = 1024;
const NATIVE_COMPILE_OP_BUDGET: usize = 200_000;

fn native_compile_budget() -> Option<(usize, usize)> {
    match std::env::var("JX_NATIVE_COMPILE_BUDGET") {
        Ok(s) if s.trim() == "0" => None,
        Ok(s) => Some((
            s.trim().parse().unwrap_or(NATIVE_COMPILE_FUNCTION_BUDGET),
            NATIVE_COMPILE_OP_BUDGET,
        )),
        Err(_) => Some((NATIVE_COMPILE_FUNCTION_BUDGET, NATIVE_COMPILE_OP_BUDGET)),
    }
}

fn parse_legacy(source: &str) -> Result<(jx_ir::frontend::Program, bool), String> {
    use jx_ir::frontend::{self, Stmt};
    match frontend::parse(source) {
        Ok(p) => Ok((p, false)),
        Err(e) if e.contains("Illegal return statement") => {
            let wrapped = format!("function __main_wrapper__() {{ {} }}", source);
            let mut wp = frontend::parse(&wrapped)?;
            let Some(Stmt::Function(f)) = wp.body.pop() else {
                return Err("driver: wrapper function vanished".into());
            };
            wp.body = f.body;
            Ok((wp, true))
        }
        Err(e) => Err(e),
    }
}
fn run(
    source: &str,
    source_path:&std::path::Path,
    module_goal:bool,
    prelude_path:Option<&str>,
    dump_ir: bool,
    check_only: bool,
    parse_only: bool,
    pins: bool,
    profile: Option<&jx_ir::ssa::braun::Profile>,
    lower_err_only: bool,
    tier:CliTier,
    tier_trace:bool,
    backend:Option<jx_ir::backend::metal_dispatch::NativeBackend>,
) -> Result<(), String> {
    // The Metal entry is the only consumer, and it is compiled out without
    // the LLVM backend — the same pattern `dispatch_verified_bytecode_v2`
    // uses for `admit_native`.
    #[cfg(not(feature="llvm-backend"))]
    let _ = backend;
    use jx_ir::frontend;
    use jx_ir::lower::AstLowerer;
    use jx_ir::region::Region;

    // 1. Parse.
    let (mut program, program_wrapped)=if module_goal{(frontend::parse_module_program(source)?, true)}else if parse_only{
        (frontend::parse_script_only(source).map_err(|e|if e.starts_with("module syntax"){format!("SyntaxError: {e}")}else{e})?, true)
    }else{parse_legacy(source)?};
    // `program` equals a fresh `frontend::parse(source)` only when it was neither
    // wrapped for a top-level `return` nor re-parsed below; the Metal C1 receiver
    // reuses it in that case instead of parsing the source a third time.
    let mut program_plain_parse = !program_wrapped;
    if parse_only {
        return Ok(());
    }
    // The module-goal pre-scan fires on any top-level `import`/`export`
    // *token*, which includes `export` written in its escaped identifier form
    // (`\u0065xport`) and used as a property or method name — test262's
    // `…-export-escaped` family. Such a file is still an ordinary Script, and
    // node only falls back to the module goal when the Script parse itself
    // fails. Re-parsing in the Script goal keeps those programs off the module
    // path (where both tiers refused them outright) and, just as importantly,
    // out of module strictness: silently running Script code as a module would
    // turn sloppy assignments into TypeErrors.
    if program.module_goal && !module_goal {
        if let Ok(script)=frontend::parse_script_only(source) {
            program=script;
            program_plain_parse = false;
        }
    }
    // node v22 automatic module detection: a top-level `await` makes the file a
    // module — a *Script* cannot contain one. Our Script-goal parser accepts a
    // top-level `await` (`top_level_await_operand`, so a `.js` whose only
    // module-only construct is TLA still parses), but the Program it yields is
    // a Script carrying a top-level await, which is not a Script at all. Run
    // through the Script + dynamic-import lane, that program leaves the entry
    // suspended at `root_awaiting`; the post-run module-graph drain then tries
    // to enter a freshly loaded unit while the root is still awaiting and the
    // VM rejects it ("cannot enter another unit while guest execution is
    // active") — an engine-internal string surfaced as the program's failure
    // (e.g. `const ns = await import("./dep.js")`). Re-parse such a file in the
    // module goal so it is evaluated as the module it is, exactly as
    // `node file.js` does (verified against node v22.24.0, whose default
    // `--experimental-detect-module` runs a `.js` whose only module-only syntax
    // is a top-level `await` as ESM). The switch fires only when the module
    // parse actually carries a top-level `await` (`ModuleInfo::has_tla`), so an
    // ordinary Script — or one whose only `await`s are inside functions — is
    // untouched, and a file that has a top-level `await` but is not valid module
    // source stays a Script (node likewise reports the classic-script
    // SyntaxError in that case). The reference-only audit lane keeps its
    // historical Script oracle and is not re-routed.
    if !module_goal && !program.module_goal && tier!=CliTier::ReferenceOnly && source.contains("await") {
        if let Ok(module_program)=frontend::parse_module_program(source) {
            if module_program.module.as_ref().is_some_and(|m|m.has_tla) {
                program=module_program;
                program_plain_parse = false;
            }
        }
    }
    // Only a program that is *still* in the module goal after that re-parse
    // needs the module-aware path: real import/export declarations, top-level
    // `await`, `import.meta`. `needs_module_path()` is deliberately NOT
    // consulted here. It is a conservative routing hint (dynamic `import(…)`,
    // `import.meta`, a strict direct-eval early error, an `import(…)` inside an
    // eval string) that also fires on ordinary Scripts, and it routed 41 valid
    // script tests (`…-script-code-valid`, `…-export-escaped`) into a hard
    // refusal of *both* tiers. A Script stays a Script: the compiled path
    // lowers a reached `import(…)` to a trap site (dead ones keep compiling),
    // so nothing here can resolve a specifier against the wrong base or answer
    // a module semantic with a script one.
    let module=program.module_goal;
    if tier==CliTier::ReferenceOnly {
        // Explicit offline oracle. No production branch enters this block.
        let mut interp=jx_ir::reference::interpreter::Interpreter::new();
        if tier_trace{eprintln!("JX-TIER-ENTER: interpreter");}
        if let Some(path)=prelude_path{
            let prelude=std::fs::read_to_string(path).map_err(|e|format!("cannot read prelude: {e}"))?;
            let script=frontend::parse(&prelude)?;
            if script.module_goal{return Err("SyntaxError: prelude must be script source".into());}
            interp.set_source_path(std::path::Path::new(path));
            interp.run_program(&script)?;
        }
        interp.set_source_path(source_path);
        let v=interp.run_program(&program)?;
        if !module&&!prelude_path.is_some()&&!matches!(v,jx_ir::reference::interpreter::Value::Undefined)&&!interp.did_print(){
            println!("{}",interp.format_value(&v));
        }
        trace_tier("interpreter",tier_trace);
        return Ok(());
    }
    if let Some(path) = prelude_path {
        if !module { return Err("separate Script prelude currently requires a module entry".into()); }
        if matches!(tier,CliTier::MetalOnly|CliTier::LegacyNativeOnly) { return Err("separate module prelude requires the bytecode VM".into()); }
        let prelude = std::fs::read_to_string(path).map_err(|e|format!("cannot read prelude: {e}"))?;
        if program.import_meta || program.dynamic_import || program.module.as_ref().is_some_and(|m|!m.requests.is_empty()){
            return vm_selected_graph(&prelude,&program,source_path,tier_trace);
        }
        return vm_selected_with_prelude(&prelude, &program, tier_trace);
    }
    if module {
        if matches!(tier,CliTier::MetalOnly|CliTier::LegacyNativeOnly) {
            return Err("module execution requires the bytecode VM".into());
        }
        // A genuine module goal (real import/export declarations, top-level
        // `await`, `import.meta`). The generic bytecode path owns it: it
        // parses in the module goal (`parse_module_program`), so module
        // strictness and linkage are the VM's, not a script's. Routing here
        // rather than refusing outright recovered the dynamic-import
        // FIXTUREs (baseline PASS) that the previous hard refusal cost, and a
        // missing specifier is a `ReferenceError` — never a silent success.
        if program.import_meta || program.dynamic_import || program.module.as_ref().is_some_and(|m|!m.requests.is_empty()){
            return vm_selected_graph("",&program,source_path,tier_trace);
        }
        return vm_selected(source,true,true,tier_trace,false);
    }
    if program.dynamic_import{
        if matches!(tier,CliTier::MetalOnly|CliTier::LegacyNativeOnly){
            return Err("dynamic import requires the bytecode VM".into());
        }
        return vm_selected_script_import(&program,source_path,tier_trace);
    }
    // The explicit VM lane must be selected before any heuristic route.
    // Module-sensitive Scripts and scoped direct eval use verified bytecode
    // even in the hybrid lane; only the explicit reference lane may execute
    // the AST interpreter. Native-only requests decline before guest entry.
    if tier==CliTier::VmOnly {
        return vm_selected(source,true,false,tier_trace,false);
    }
    if program.needs_module_path() || fn_scoped_direct_eval_var(&program) {
        return native_declined(tier,source,"module-sensitive or dynamic scope requires VM".into(),tier_trace);
    }

    // Native compile-time budget, cheap pass: a script that declares more than
    // `NATIVE_COMPILE_FUNCTION_BUDGET` top-level functions would spend minutes
    // in the whole-program T2 emitter (see `NATIVE_COMPILE_FUNCTION_BUDGET`).
    // Only the top-level `function` declarations are counted here -- no AST
    // walk -- so an ordinary program pays nothing, and the exact lowered count
    // below is the back-stop for nested functions. Fail-closed: only the tier
    // changes, nothing has executed, and the verified bytecode answers.
    if !dump_ir && !check_only && !lower_err_only && !pins && profile.is_none()
        && !matches!(tier, CliTier::MetalOnly | CliTier::LegacyNativeOnly)
    {
        if let Some((fn_budget, _)) = native_compile_budget() {
            let mut top_fns = 0usize;
            for s in &program.body {
                if matches!(s, jx_ir::frontend::Stmt::Function(_)) {
                    top_fns += 1;
                }
            }
            if top_fns > fn_budget {
                let why = format!(
                    "fallback: the script declares {top_fns} top-level functions, over the native compile budget ({fn_budget}), and the whole-program T2 emitter grows super-linearly with function count, so the verified-bytecode VM (linear compile) answers",
                );
                if tier_trace { eprintln!("JX-NATIVE-COMPILE-DECLINE: {why}"); }
                return vm_selected(source, true, false, tier_trace, false)
                    .map_err(|e| format!("native: {why}; {e}"));
            }
        }
    }

    // 2. Lower to SSA.
    //
    // Legacy SSA lowering remains a restricted native subset. Reject before
    // entry, or route to verified bytecode; never run the AST oracle here.
    //
    // Admission is the lowering's own verdict. Unsupported completion
    // representation is screened before native entry by the gate below;
    // execution after an observable effect must never be replayed.
    let mut region = Region::new();
    let lowered = match AstLowerer::new(&mut region).lower_program(&program) {
        Ok(l) => l,
        Err(ssa_err) => {
            if lower_err_only {
                return Err(ssa_err);
            }
            // Native lowering has not executed guest code, so falling back
            // to the existing verified register-bytecode VM is safe.
            // The AST reference evaluator is only for explicit reference-only
            // mode: it is never a production execution tier.
            return native_declined(
                tier, source,
                format!("legacy native lowering declined before entry: {ssa_err}"),
                tier_trace,
            );
        }
    };
    let mut lowered = lowered;
    let main_completion_type = lowered.main_completion_type.clone();

    if dump_ir {
        for f in &lowered.functions {
            print_function(f);
        }
        return Ok(());
    }

    if check_only {
        println!(
            "ok: {} function(s), {} shape(s)",
            lowered.functions.len(),
            lowered.shapes.len()
        );
        return Ok(());
    }

    // Native compile-time budget, exact pass: the lowered unit's own counts (a
    // nested function bundle can pass the cheap top-level count and still carry
    // thousands of functions; a single function can carry a pathological op
    // count). See `NATIVE_COMPILE_FUNCTION_BUDGET` for the measured curve and
    // the fail-closed argument.
    if !lower_err_only && !pins && profile.is_none()
        && !matches!(tier, CliTier::MetalOnly | CliTier::LegacyNativeOnly)
    {
        if let Some((fn_budget, op_budget)) = native_compile_budget() {
            let fns = lowered.functions.len();
            let ops: usize = lowered
                .functions
                .iter()
                .map(|f| {
                    f.blocks
                        .as_slice()
                        .iter()
                        .map(|b| b.ops.as_slice().len())
                        .sum::<usize>()
                })
                .sum();
            if fns > fn_budget || ops > op_budget {
                let why = format!(
                    "fallback: the lowered native unit is over the compile budget ({fns} functions / {ops} ops; budget {fn_budget} functions / {op_budget} ops), and the whole-program T2 emitter grows super-linearly with function count, so the verified-bytecode VM (linear compile) answers",
                );
                if tier_trace { eprintln!("JX-NATIVE-COMPILE-DECLINE: {why}"); }
                return vm_selected(source, true, false, tier_trace, false)
                    .map_err(|e| format!("native: {why}; {e}"));
            }
        }
    }

    // LLVM is preferred for verified admitted scalar functions. The
    // legacy native emitter remains a separately identified transitional
    // backend for the other closed-world fast paths, not a Metal pass.
    if tier!=CliTier::LegacyNativeOnly && !lower_err_only && !pins && profile.is_none(){
        #[cfg(feature="llvm-backend")]
        {
            use jx_ir::backend::metal_dispatch::TransferVerdict;
            use jx_ir::reference::interpreter::Value;

            // C1 (BASELINE F1): publish the JX-VM receiver around the whole
            // compile-and-enter window, not just the call. A runtime shim's
            // decline inside an admitted unit then hands its continuation to
            // the VM instead of ending the process, which is what makes a
            // wider indirect call safe to admit: the native frame performs
            // the call, and when it cannot, the VM re-executes the entry and
            // answers. Without a published receiver the same program exits 1
            // with a runtime trap, which is strictly worse than running it.
            //
            // The receiver is the *only* thing published. The bytecode↔MSSA
            // resume PC is deliberately left unset: this path lowers the
            // program twice, through two independent frontends, so no
            // truthful per-guard PC exists here, and a record built from a
            // guessed one would resume the VM at the wrong instruction. With
            // no resume PC the producer emits no C4 records at all, so a
            // failed guard keeps its generic trap — exactly the behaviour
            // before this publication, and the emitted image is unchanged.
            //
            // A program the bytecode frontend refuses simply runs without a
            // receiver: the pre-C1 path, never a wrong answer.
            let receiver_module = (|| -> Result<
                (jx_ir::vm::bytecode::BytecodeModule, Vec<Option<std::rc::Rc<str>>>),
                String,
            > {
                let bc = if program_plain_parse {
                    // Reuse the AST the driver already parsed and lowered (the
                    // receiver bytecode must describe the same program the SSA
                    // was lowered from, and a plain Script parse is exactly that
                    // AST), skipping a redundant third `parse(source)`.
                    jx_ir::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&program)?
                } else {
                    let prog = jx_ir::frontend::parse(source).map_err(|e| format!("parse: {e}"))?;
                    jx_ir::lower::semantic_to_bytecode::BytecodeLowerer::lower_program(&prog)?
                };
                jx_ir::vm::verify_module(&bc.module).map_err(|e| format!("bytecode verify: {e:?}"))?;
                Ok((bc.module, bc.fn_sources))
            })();
            let mut vm = jx_ir::vm::interpreter::Interpreter::new();
            if let Ok((module, fn_sources)) = &receiver_module {
                // `Function.prototype.toString` (ES §20.2.4.6 [[SourceText]]):
                // the exact source text for the receiver's functions, the same
                // table the verified-bytecode lane installs, so a native body
                // that parks the operation on the JX-VM answers the same text.
                // Validated against `module.functions`, so a mismatch falls
                // back instead of answering another function's text.
                vm.eval_cache.set_fn_sources(fn_sources, &module.functions);
            }
            let entered = match &receiver_module {
                Ok((module, _)) => metal_enter_aligned(
                    &lowered, tier, tier_trace, backend, module, &mut vm,
                ),
                Err(_) => Ok(match metal_enter(&lowered, tier, tier_trace, backend)? {
                    MetalOutcome::Entered(value, verdict) => Some((value, verdict)),
                    MetalOutcome::Declined(_) => None,
                }),
            };
            let entered = match entered {
                Ok(value) => value,
                Err(reason) if reason.contains("JX-METAL-STACK-DECLINED") => {
                    return native_declined(tier, source, reason, tier_trace);
                }
                Err(reason) => return Err(reason),
            };
            match entered {
                None => {}
                Some((value, verdict)) => {
                    if verdict == TransferVerdict::Resumed {
                        // The VM re-executed the entry function and produced
                        // the program's own output; echo only what the VM
                        // tier would, so a printing program is not printed
                        // twice and a silent one still renders its completion.
                        if !vm.printed && echo_completion_allowed(&vm, &value) {
                            println!("{}", vm.format_completion(&value));
                        }
                        if tier_trace{eprintln!("JX-C1-HANDOFF: resumed");}
                    } else if verdict == TransferVerdict::Declined {
                        // A refused transfer: the native frame kept its generic
                        // answer, which is the verdict word and not a JS
                        // result. Echoing it would answer with a number the
                        // program never computed, so the unit declines here and
                        // the generic path — which is always correct — answers
                        // instead. The VM realm is untouched by a refusal, so
                        // falling through is safe.
                        return native_declined(
                            if lower_err_only || check_only || dump_ir { CliTier::MetalOnly } else { tier },
                            source,
                            "Metal scalar bridge: a native exit could not transfer to the JX-VM".into(),
                            tier_trace,
                        );
                    } else if !echo_completion_allowed(&vm, &value) {
                        // `JX_ECHO_COMPLETION` asked for silence: the native
                        // scalar answer is discarded, exactly like node.
                    } else {
                        match value {
                            Value::Int(n)=>println!("{n}"),
                            // A boolean completion — or a program whose entire
                            // output is one `print(<bool>)`, which the metal
                            // path returns as the printed word. node renders
                            // the JS Boolean as `true`/`false`, so the echo
                            // does too: `println!` on a Rust `bool` is exactly
                            // that spelling, and it is the same rendering the
                            // VM's own completion echo uses.
                            Value::Bool(b)=>println!("{b}"),
                            // A string completion: the interned identity the
                            // bridge proved, resolved through this program's
                            // identity table by `native_string_completion`. node
                            // renders the JS string's characters as they are —
                            // no quotes, no escaping — and `println!` on a Rust
                            // `String` is exactly that rendering, the same one
                            // the VM's own completion echo uses.
                            Value::String(s)=>println!("{s}"),
                            Value::Float(n)|Value::Number(n)=>println!("{}",jx_ir::backend::x86_64::format_f64_v8(n)),
                            _=>return Err("Metal scalar completion ABI mismatch".into()),
                        }
                    }
                    trace_tier("compiled",tier_trace);
                    return Ok(());
                }
            }
        }
        #[cfg(not(feature="llvm-backend"))]
        if tier==CliTier::MetalOnly{return Err("LLVM Metal backend disabled at build time".into());}
    }else if tier==CliTier::MetalOnly{
        return Err("LLVM Metal does not yet support legacy diagnostic/profile/pin mode".into());
    }

    // Legacy-native continuation gate. The legacy emitter plants a deliberate
    // unconditional sentinel trap (the `1/0` I32Div that
    // `legacy_ssa_has_generic_fallback_site` detects) for a semantic op it
    // cannot lower, and that trap has no verified post-effect VM continuation —
    // so the legacy path must not enter a program that carries one. The Metal
    // path above already ran with the C1 receiver published (BASELINE F1): a
    // generic site there hands its continuation to the VM instead of ending the
    // process, which is exactly what lets these programs reach the native
    // bridge at all. This gate now guards only the legacy emitter, which has no
    // such handoff. Fail-closed: a program the Metal path declined AND that
    // still carries a legacy sentinel refuses here rather than trapping, so the
    // generic path stays the correctness floor.
    if legacy_ssa_has_generic_fallback_site(&lowered.functions) {
        return native_declined(
            tier,source,
            "native IR contains a semantic operation without a checked continuation".into(),
            tier_trace,
        );
    }

    // Pre-entry decline: a self-accumulating string build (see
    // `string_accumulation_decline`) exhausts the legacy backend's fixed string
    // arena and traps *after* earlier output has escaped, where no VM replay is
    // possible -- truncated output and exit 1 on the default tier, while node
    // and `--tier=vm-only` answer the whole program. Run the verified JX-VM,
    // whose rope builder is the correctness floor, from the start. The pure VM
    // (not the per-function native unit) is chosen because that unit still parks
    // each string op on the same arena, so a large append build would thrash it.
    if let Some(why) = string_accumulation_decline(&lowered.functions) {
        if matches!(tier, CliTier::MetalOnly | CliTier::LegacyNativeOnly) {
            return Err(why);
        }
        if tier_trace { eprintln!("JX-NATIVE-DECLINED: {why}"); }
        return vm_selected(source, true, false, tier_trace, false)
            .map_err(|e| format!("native: {why}; {e}"));
    }

    // 2a-pre0. Completion-renderability gate. The host — not the generated
    //     code — renders <main>'s completion value, and only for the handful
    //     of types it can print (see the echo at the end of this function).
    //     A program that issued no print of its own and whose completion is,
    //     say, a string would run to the end of the native path and then fail
    //     with "compiled completion representation unavailable": a hard error
    //     after guest entry, with no replay. That is strictly worse than
    //     declining here, because the VM renders every value. So refuse
    //     *before* entry, exactly where the lowering's own verdict is already
    //     honoured — the compiled tier keeps every program it can actually
    //     finish, and loses only the ones it could not have printed anyway.
    if !program_prints(&lowered.functions) && !completion_renderable(&lowered.main_completion_type) {
        return native_declined(
            if lower_err_only || check_only || dump_ir { CliTier::MetalOnly } else { tier },
            source,
            "fallback: <main>'s completion value has no native rendering and the program prints nothing"
                .into(),
            tier_trace,
        );
    }

    // 2a-pre. Snapshot the pinned-set metric on the IR exactly as the lowerer
    //     emitted it — the same IR `--dump-ir` prints — before any driver pass
    //     (2b/2c retyping, 2d SROA promotion) may rewrite it. The metric
    //     measures the program's speculative content (the guards its lowering
    //     carries), not the state of a later optimization: promoting a
    //     non-escaping object literal to registers deletes its `GuardShape`
    //     sites, and a number that moved whenever an unrelated pass landed
    //     could not serve as the P6 ratchet (tests/p6_pins_gate.rs) nor as the
    //     `with`-lowering proof (tests/dynamic.rs `with_pins`: one pin per
    //     guarded field read). Keyed by `FId` so the report below stays aligned
    //     with the module whatever the promotion does to the function list.
    let pinned_snapshot: std::collections::HashMap<u32, (u32, f64)> = lowered
        .functions
        .iter()
        .map(|f| {
            let r = jx_ir::tiers::t1_speculative::compute_pinned_set(f, profile);
            (f.id.0, (r.pins, r.weighted))
        })
        .collect();

    // 2b. Rewrite Bool/Null-typed `print` arguments so they render as
    //     `true`/`false`/`null` (matching node) instead of the `1`/`0`/`0` the
    //     integer print path emits. Done here, in the driver, because the print
    //     builtins live in the backend. Runs only on the compile+execute path,
    //     so `--dump-ir` and `--check` still see the untouched IR.
    let print_rewritten =
        rewrite_bool_null_prints(&mut lowered.functions, &lowered.shapes, &mut region);

    // 2c. Publish the print table the object/array/function print helper reads,
    //     and retype the `Load`/`LoadElem` that defines an object-typed `print`
    //     argument so the backend can recognise it. Both run only on the
    //     compile+execute path, like the rewrite above.
    let var_names = inferred_var_names(&program, &lowered.functions);
    let print_table = build_print_table(&lowered.functions, &lowered.shapes, &var_names);
    retype_object_prints(&mut lowered.functions, &lowered.shapes, &print_table.rets);
    let print_table: &'static jx_ir::backend::x86_64::JxPrintTable = Box::leak(Box::new(print_table));
    jx_ir::backend::x86_64::set_print_table(print_table);

    // 2d. P2 escape analysis + SROA promotion: run the fixed point once per
    //     function, then promote every `NoEscape` allocation whose SROA plan
    //     is unblocked — its fields become registers and the object disappears
    //     from the IR (`opt::escape::promote`). The fixed point is re-run on
    //     the promoted IR and *that* result is published, so every compile of
    //     a function — including the tier dispatcher's T2 bodies, which call
    //     `X86Codegen::new` — sees the promoted IR and stack-allocates only the
    //     remaining `NoEscape` sites (the alloca path is the fallback for the
    //     allocations the plan blocked). Each result and the map are leaked
    //     (AGENTS.md rule 11): compiled code outlives the compile that read
    //     them. A site the backend's own checks decline still falls back to
    //     the bump heap inside the backend.
    {
        let mut table: std::collections::HashMap<u32, &'static jx_ir::opt::escape::EscapeResult> =
            std::collections::HashMap::new();
        for f in lowered.functions.as_mut_slice().iter_mut() {
            let fid = f.id.0;
            let r = jx_ir::opt::escape::analyze(&*f);
            // SROA promotion is an optimization, never a correctness
            // requirement: the backend's alloca path handles an un-promoted
            // allocation. So if `promote` ever panics (e.g. on a zero-field
            // object literal), keep the un-promoted function and carry on —
            // a compiler panic must never become a program crash.
            //
            // The same rule covers a function step 2b rewrote: its new arm and
            // continuation blocks thread values across fresh edges, and
            // `promote` mis-rewrites a promotion whose pointer travels over one
            // of them — it deletes the allocation but leaves the receiving
            // parameter object-typed, then feeds that parameter the field's
            // `null` constant. Measured: `var o={n:null}; print(o.n);
            // print(o.n===null);` segfaulted in memory (and in an emitted
            // image) because the `guard_shape` that followed dereferenced
            // address 0. Keeping such a function on the alloca path is the
            // correctness floor.
            let sroa_ok = !print_rewritten.contains(&fid);
            let prev_hook = std::panic::take_hook();
            std::panic::set_hook(Box::new(|_| {}));
            let promoted = if sroa_ok {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    jx_ir::opt::escape::promote(&*f, &r)
                }))
            } else {
                Err(Box::new("SROA skipped: the print rewrite owns this CFG")
                    as Box<dyn std::any::Any + Send>)
            };
            let _ = std::panic::take_hook();
            std::panic::set_hook(prev_hook);
            match promoted {
                Ok(promoted) => {
                    let r2: &'static jx_ir::opt::escape::EscapeResult =
                        Box::leak(Box::new(jx_ir::opt::escape::analyze(&promoted)));
                    table.insert(fid, r2);
                    *f = promoted;
                }
                Err(_) => {
                    // Un-promoted: publish the analysis of the function as it
                    // stands and leave the allocation to the alloca path.
                    table.insert(fid, Box::leak(Box::new(r)));
                }
            }
        }
        jx_ir::backend::x86_64::set_escape_table(Box::leak(Box::new(table)));
    }

    if std::env::var("JX_DUMP_IR2").is_ok() {
        for f in &lowered.functions {
            print_function(f);
        }
    }

    // 3. Compile every function through the three-tier ship (Readme Part 12.2).
    //    The region must outlive the generated code, so it lives in `run`.
    //
    //    The lowered functions are moved into a `Module` the tier dispatch
    //    owns; `compile_with_tiers` compiles the T2 correctness floor for every
    //    function, layers T1 on top for the functions the profile earns
    //    (`score(fn) ≥ 0.9`, not stale), and installs each function's load-time
    //    dispatch pointer. With no `--profile` the AOT driver attaches no PGO
    //    profile, so every function lands on the T2 floor (Readme Part 12.2's
    //    default arm) — which is what keeps a profile-free compile
    //    byte-for-byte identical to the single-tier build it replaces.
    let global_slots = lowered.global_slots;
    let shapes = std::mem::take(&mut lowered.shapes);
    let functions = std::mem::take(&mut lowered.functions);
    let fn_ctor_srcs = std::mem::take(&mut lowered.fn_ctor_srcs);
    let mut module = jx_ir::ssa::braun::Module {
        globals: Vec::new(),
        shapes: Vec::new(),
        functions: {
            let mut av = jx_ir::region::ArenaVec::new(&mut region);
            for f in functions {
                av.push(f);
            }
            av
        },
        transitions: Default::default(),
        trap_table: Default::default(),
        gc_map: Default::default(),
        pic_tables: Vec::new(),
        pgo: None,
        perf_map: Default::default(),
    };
    jx_ir::tiers::dispatch::compile_with_tiers(&mut region, &mut module, profile)?;

    // 3-T0. Make the T0 runtime compiler reachable (Readme "JX-IR Dynamic"
    //     7.3). Every self-contained `Function`-constructor body the lowering
    //      recorded is compiled here through `T0Compiler` and its body is
    //      installed as that function's dispatched code. T0 is fully generic
    //      and correct, and a self-contained body needs no caller scope and no
    //      globals, so the runtime compiler produces the right answer in
    //      isolation; a body that reaches a global or calls another function is
    //      left on the in-lowering body, where those references resolve. The
    //      `CompiledCode` T0 returns owns its bytes, so the scratch region and
    //      module it borrowed are dropped here without dangling (rule 11).
    for (fid, source, self_contained) in &fn_ctor_srcs {
        if !*self_contained {
            continue;
        }
        let idx = (fid.0 as usize).saturating_sub(1);
        if idx >= module.functions.as_slice().len() {
            continue;
        }
        let mut scratch_region = jx_ir::region::Region::new();
        let scratch_functions = jx_ir::region::ArenaVec::new(&mut scratch_region);
        let mut scratch_module = jx_ir::ssa::braun::Module {
            globals: Vec::new(),
            shapes: Vec::new(),
            functions: scratch_functions,
            transitions: Default::default(),
            trap_table: Default::default(),
            gc_map: Default::default(),
            pic_tables: Vec::new(),
            pgo: None,
            perf_map: Default::default(),
        };
        let mut t0 = jx_ir::dynamic::t0_runtime::T0Compiler::new(&mut scratch_region, &mut scratch_module);
        if let Ok(code) = t0.compile_callable(source, "anonymous".to_string()) {
            let func = &mut module.functions.as_mut_slice()[idx];
            func.body_t2 = Some(code);
            let t2_ptr = func
                .body_t2
                .as_mut()
                .map(|c| c as *mut jx_ir::ssa::braun::CompiledCode)
                .unwrap_or(std::ptr::null_mut());
            func.dispatch.store(t2_ptr, std::sync::atomic::Ordering::Release);
        }
        // A T0 failure leaves the in-lowering body in place — it is already
        // correct, so the program still runs.
    }

    // 3a. Pinned-set metric (AGENTS.md §0.2, CI gate P6): after every compile,
    //     one line per function on stderr — **only under `--pins`**, which is
    //     what the interface contract at the top of this file documents
    //     (`jx --pins file.js` … one `fn: hot_path_pins = N (weighted)` line
    //     per function on stderr). The report is a *diagnostic*: printing it
    //     unconditionally made every program write to stderr that node leaves
    //     empty, which AGENTS.md §5.2 forbids ("no stray `eprintln!`") and
    //     which every stderr-comparing test and differential had to strip.
    //     Stdout was never touched either way, so the numbers never changed a
    //     program's output — only whether stderr was empty.
    //
    //     With no `--profile` the AOT driver attaches no PGO profile, so the
    //     weight is the static structural estimate; with one,
    //     `compute_pinned_set` runs in PROFILE mode and scales each pin by the
    //     profile's measured entry count for its function (see
    //     `t1_speculative::estimate_execution_weight`).
    //
    //     The numbers themselves are the pre-promotion snapshot taken at 2a-pre:
    //     SROA can delete a function's guards (a promoted object literal keeps
    //     none), and the pinned set is a property of the lowering, so it is
    //     measured before any pass may rewrite it away. A function the
    //     snapshot somehow missed (it cannot — the list is the same one the
    //     module was built from) falls back to a live measurement.
    for f in module.functions.as_slice() {
        // `JX_DUMP_BYTES=1` is an independent debug switch for the emitted
        // bytes; it stays reachable without `--pins`.
        if std::env::var("JX_DUMP_BYTES").is_ok() {
            if let Some(body) = jx_ir::tiers::dispatch::dispatched_body(f) {
                let bytes =
                    unsafe { std::slice::from_raw_parts(body.code_ptr, body.code_size) };
                let name = format!("/tmp/be/bytes_{}.bin", f.name);
                let _ = std::fs::write(&name, bytes);
                eprintln!("dumped {} bytes to {}", bytes.len(), name);
            }
        }
        if !pins {
            continue;
        }
        let (pin_count, pin_weighted) = pinned_snapshot
            .get(&f.id.0)
            .copied()
            .unwrap_or_else(|| {
                let r = jx_ir::tiers::t1_speculative::compute_pinned_set(f, profile);
                (r.pins, r.weighted)
            });
        eprintln!(
            "{}: hot_path_pins = {} ({})",
            f.name,
            pin_count,
            fmt_weighted(pin_weighted)
        );
    }

    // 3b. Resolve cross-function calls. `Op::FuncAddr` left a hole in each
    //     referring function; the target's entry address is only known now
    //     that every function has been compiled. `<main>` is `FId(1)` and sits
    //     at index 0, so a function's index is `fid - 1`. The entry is the
    //     function's *dispatched* body (T2 here, T1 where a profile earns it).
    let entries: Vec<*const u8> = module
        .functions
        .as_slice()
        .iter()
        .map(|f| {
            jx_ir::tiers::dispatch::dispatched_body(f)
                .map(|c| c.entry_ptr() as *const u8)
                .unwrap_or(std::ptr::null())
        })
        .collect();

    // If any function lacks a dispatched native body, refuse entry before
    // guest execution and run the verified bytecode path. Never call through
    // a null native entry and never invoke the reference AST evaluator.
    if entries.iter().any(|&e|e.is_null()){
        return native_declined(tier,source,
            "native function entry missing; verified bytecode fallback".into(),
            tier_trace);
    }
    // Publish the code-address → name map the function print helper reads, so a
    // function reached through a field, an element or a call result names itself
    // exactly as a direct reference does. Built here because the entry addresses
    // only exist once every function has been compiled.
    {
        // node infers a function expression's name from the variable it
        // initialises (`let g = function(){}` names it `g`) and from the object
        // property it fills (`{f: function(){}}` names it `f`); the lowering
        // records neither, naming every expression `<anonymous>`. Recover both
        // here. A function passed as an argument or held in an array element
        // keeps no name in either scheme, so it stays anonymous — matching node.
        let var_names = inferred_var_names(&program, module.functions.as_slice());
        let mut map: std::collections::HashMap<usize, String> = std::collections::HashMap::new();
        for (i, &addr) in entries.iter().enumerate() {
            if let Some(f) = module.functions.as_slice().get(i) {
                let mut name = f.name.clone();
                if name.is_empty() || name == "<anonymous>" {
                    if let Some(inferred) = var_names.get(&f.id.0).cloned() {
                        name = inferred;
                    } else if let Some(inferred) =
                        inferred_field_name(module.functions.as_slice(), &shapes, f.id)
                    {
                        name = inferred;
                    }
                }
                map.insert(addr as usize, name);
            }
        }
        let map: &'static std::collections::HashMap<usize, String> = Box::leak(Box::new(map));
        jx_ir::backend::x86_64::set_print_func_names(map);
    }

    // 3a-bis. Linux perf-map (Readme Part 16). Every function's code lives in
    //     an anonymous executable mapping with no symbol table, so `perf`
    //     would report raw addresses. Writing `/tmp/perf-<pid>.map` — one
    //     `<start> <size> <name>` line per function, the name carrying its
    //     tier and fn_id — makes the generated code profileable by name.
    //     Opt-in via `JX_PERF_MAP` (like `JX_DUMP_BYTES`): a compile that
    //     isn't being profiled shouldn't drop a file as a side effect. The
    //     path is printed to stderr so the invocation is self-describing.
    if std::env::var("JX_PERF_MAP").is_ok() {
        use jx_ir::tiers::dispatch::DispatchTier;
        let symbols: Vec<jx_ir::backend::perfmap::Symbol> = module
            .functions
            .as_slice()
            .iter()
            .filter_map(|f| {
                let body = jx_ir::tiers::dispatch::dispatched_body(f)?;
                let tier = match jx_ir::tiers::dispatch::dispatch_tier(f, profile) {
                    DispatchTier::T1 => "T1",
                    DispatchTier::T2 => "T2",
                    DispatchTier::T3 => "T3",
                };
                Some(jx_ir::backend::perfmap::Symbol {
                    start: body.code_ptr as usize,
                    size: body.code_size,
                    name: format!("{} [tier={} fid={}]", f.name, tier, f.id.0),
                })
            })
            .collect();
        match jx_ir::backend::perfmap::write(&symbols) {
            Ok(p) => eprintln!("perf-map written to {}", p.display()),
            Err(e) => eprintln!("perf-map write failed: {}", e),
        }
    }

    for f in module.functions.as_mut_slice() {
        if let Some(code) = jx_ir::tiers::dispatch::dispatched_body_mut(f) {
            let patches = std::mem::take(&mut code.func_patches);
            for (offset, fid) in patches {
                let idx = (fid as usize).saturating_sub(1);
                if let Some(&target) = entries.get(idx) {
                    code.patch_func_addr(offset, target);
                }
            }
        }
    }

    // 3c. Resolve the globals area. A function body has no frame to read a
    //     caller's global from, so every mutable global lives in one shared
    //     area and each `Op::GlobalBase` hole is filled with its address. The
    //     area is leaked: generated code outlives this call and holds raw
    //     pointers into it (AGENTS.md rule 11).
    let n_slots = global_slots.max(1);
    let globals: Vec<i64> = vec![0; n_slots];
    let globals = globals.into_boxed_slice();
    let globals_base = Box::leak(globals).as_ptr() as *const u8;
    for f in module.functions.as_mut_slice() {
        if let Some(code) = jx_ir::tiers::dispatch::dispatched_body_mut(f) {
            let patches = std::mem::take(&mut code.global_patches);
            for offset in patches {
                code.patch_global_addr(offset, globals_base);
            }
        }
    }

    // 4. Execute <main>.
    //
    // A program that prints for itself drives its own output; echoing the
    // return value as well would just be noise (and `print` yields undefined).
    // A Map/Set/`has`/`delete`/`get` print is a `Call` to a host helper rather
    // than a `Print` op, so its `FuncAddr` in the reserved range counts as a
    // print too — otherwise such a program would echo `<main>`'s return value.
    let prints = module.functions.as_slice().iter().any(|f| {
        f.blocks
            .as_slice()
            .iter()
            .flat_map(|b| b.ops.as_slice())
            .any(|o| {
                matches!(
                    o,
                    jx_ir::ssa::braun::Op::Print { .. }
                        | jx_ir::ssa::braun::Op::PrintF64 { .. }
                        | jx_ir::ssa::braun::Op::PrintStr { .. }
                ) || matches!(
                    o,
                    jx_ir::ssa::braun::Op::FuncAddr { fid }
                        if is_print_helper_fid(fid.0)
                )
            })
    });
    let main = jx_ir::tiers::dispatch::dispatched_body(&module.functions[0])
        .ok_or_else(|| "no dispatched body for <main>".to_string())?;
    // 3d. Make the T0 runtime compiler reachable from *generated* code: a
    //     non-literal `eval(s)` lowers to a call to the `FID_EVAL_COMPILE` host
    //     helper, which reads this slot and lands in `jx_eval_compile_host`.
    //     Installed here — after the compile, before the execution — because
    //     the entry point closes over nothing and the slot only has to be live
    //     while `<main>` runs. `reset_trap` clears any earlier rejection, so a
    //     message from a previous run in this process cannot leak into this one.
    jx_ir::backend::x86_64::set_eval_compiler(jx_eval_compile_host);
    jx_ir::backend::x86_64::reset_trap();
    if tier_trace {
        // This CLI still uses the legacy x86 emitter, not the frozen
        // PC-SSA -> MSSA -> LLVM Metal artifact pipeline. Do not conflate them.
        eprintln!("JX-BACKEND: legacy-x86_64");
        eprintln!("JX-TIER-ENTER: compiled");
    }
    // Buffer native stdout for ordered emission after restoring the host fd.
    // The bytes are not discarded on a trap: guest effects must not be
    // replayed, and completed prints remain observable even on an exception.
    let scratch = std::env::temp_dir().join(format!("jx-stdout-{}", std::process::id()));
    let saved_stdout = unsafe { libc::dup(libc::STDOUT_FILENO) };
    let redirected = saved_stdout >= 0 && {
        let path = std::ffi::CString::new(scratch.as_os_str().as_encoded_bytes().to_vec());
        let mode = std::ffi::CString::new("w");
        match (path, mode) {
            (Ok(p), Ok(m)) => !unsafe { libc::freopen(p.as_ptr(), m.as_ptr(), STDOUT_FILE) }
                .is_null(),
            _ => false,
        }
    };
    let result = unsafe { main.call_i64() };
    if redirected {
        unsafe { libc::fflush(STDOUT_FILE) };
        // Rust's own stdout handle buffers too, and a `print` that ended
        // without a newline could still be sitting in it — which would make
        // the byte count below read zero while bytes had in fact been
        // produced. Flush it into the scratch file (fd 1 is still redirected
        // here) before the file is measured.
        use std::io::Write as _;
        let _ = std::io::stdout().flush();
    }
    let trap = jx_ir::backend::x86_64::last_trap();
    let heap_overflow = trap.is_some_and(is_generic_fallback_trap);
    // A native trap can happen after observable guest effects. Even if the
    // original entry had no output, we cannot prove that getters, setters,
    // host calls or mutations have not already happened — a whole-program
    // replay after such an effect would be unsound, so the default is to
    // restore the caller stdout and emit already-completed prints once. The
    // one exception is measured below (`emitted_bytes == 0`): when the native
    // run provably reached the caller with nothing, there is no effect to
    // duplicate and the generic path may answer from the start.
    let eval_reject_msg=if trap==Some(jx_ir::backend::x86_64::EVAL_REJECT_TRAP){
        jx_ir::backend::x86_64::take_eval_reject()
    }else{None};
    // Did the native run reach the caller at all? This path buffers native
    // stdout into `scratch` (`freopen`) precisely so the answer is *countable*:
    // the compiled program owns its bump heap and its globals (both discarded
    // with this process), every guest `print`/Map/Set print lands in the
    // scratch file, and no host helper in this closed-world in-memory CLI
    // writes anywhere else. A zero-length scratch file is therefore a proof
    // that no guest effect escaped — the same "pre-effect" precondition
    // `native_declined` relies on for a *pre-entry* refusal, and the one the
    // granular `baseline` unit cannot make (its native prints bypass
    // `Interpreter::printed`). `u64::MAX` when the redirect never took effect:
    // then nothing is known and the refusal below stands (fail-closed).
    let emitted_bytes = if redirected {
        std::fs::metadata(&scratch).map(|m| m.len()).unwrap_or(u64::MAX)
    } else {
        u64::MAX
    };
    // A generic-fallback trap — the fixed 16 MiB bump heap ran out
    // (`HEAP_OVERFLOW_TRAP`), or a store-growth guard fired
    // (`STORE_GROWTH_TRAP`) — is by contract "the compiled path declined this
    // program at run time; the generic path must run it instead", never a
    // program error (see `is_generic_fallback_trap` and the `compile_with_tiers`
    // note: "the driver catches it and re-runs the whole program on the
    // interpreter, which has a real generational GC"). Refusing it declined a
    // *valid* program: `var a=[]; for(i=0;i<3000;i++) a.push(i);
    // for (x of a) s+=x;` exits 1 on the hybrid tier while `--tier=vm-only`
    // answers 4498500. A `push`-grown array allocates a fresh backing store per
    // element (quadratic bytes), so past ~2.5k elements the reserve is gone
    // even though the program is perfectly ordinary.
    //
    // A pre-entry decline cannot decide this one: the same
    // `checked_i32add(array_length, 1)` + `alloc_array` shape appears inside a
    // loop in spectral, fannkuch and nbody, and whether it exhausts the reserve
    // is a *quantitative* question (trip count × live length) that no cheap
    // static rule separates from the kernels. So the decline is answered here
    // instead, under the rule the whole design already uses: replay only when
    // nothing was observable. `emitted_bytes == 0` is that proof, the replay
    // runs the verified bytecode VM from the start on a fresh realm (the
    // correctness floor, exactly `--tier=vm-only`), and a single emitted byte
    // keeps today's refusal so an effect can never be doubled.
    //
    // `--tier=metal-only` / `--tier=legacy-native-only` asked for native
    // execution explicitly, so a decline stays the hard error it always was.
    let replay_after_decline = heap_overflow
        && redirected
        && emitted_bytes == 0
        && !matches!(tier, CliTier::MetalOnly | CliTier::LegacyNativeOnly);
    if redirected {
        unsafe {
            libc::dup2(saved_stdout,libc::STDOUT_FILENO);
            libc::close(saved_stdout);
        }
        // Nothing is copied when the program is replayed: the scratch bytes
        // are zero by construction, and the VM below emits the program's whole
        // output itself. Copying them would be the double effect this rule
        // exists to prevent.
        if !replay_after_decline {
            if let Ok(bytes)=std::fs::read(&scratch){
                use std::io::Write as _;
                let mut stdout=std::io::stdout();
                let _=stdout.write_all(&bytes);
                let _=stdout.flush();
            }
        }
        let _=std::fs::remove_file(&scratch);
    }
    if let Some(trap)=trap{
        if trap==CONST_ASSIGN_TRAP {
            return Err("TypeError: Assignment to constant variable".into());
        }
        if let Some(msg)=eval_reject_msg{
            return Err(msg);
        }
        if trap==STACK_OVERFLOW_TRAP {
            // The guard fires after the recursion has already unwound, so the
            // thrown value is unrecoverable and node's message is the answer:
            // `function f(){ return f(); }` is an uncaught `RangeError` there.
            if tier_trace {
                eprintln!("JX-NATIVE-TRAP: stack overflow {trap} (no replay after guest execution)");
            }
            return Err("RangeError: Maximum call stack size exceeded".into());
        }
        let cause=if heap_overflow{"native heap/growth trap"}else{"native guard trap"};
        if replay_after_decline {
            if tier_trace {
                eprintln!(
                    "JX-NATIVE-DECLINED: {cause} {trap} before any guest effect; \
                     replaying on the verified bytecode VM"
                );
            }
            // The pure verified-bytecode VM — `allow_native_v2 = false`, so
            // this is the same engine `--tier=vm-only` runs, never a native
            // tier that could reserve the same fixed heap and trap again.
            return vm_selected(source, true, false, tier_trace, false).map_err(|e| {
                format!("native: {cause} {trap} declined before any guest effect; {e}")
            });
        }
        return Err(format!(
            "{cause} {trap}: precise VM continuation unavailable; refusing replay after guest execution"
        ));
    }
    if !prints {
        use jx_ir::Type;
        match main_completion_type {
            Some(Type::Undefined) => {}
            Some(Type::Null) => println!("null"),
            Some(Type::Bool) => println!("{}", if result == 0 { "false" } else { "true" }),
            Some(Type::F64 | Type::OrderedF64 | Type::NonNaNNonNegZeroF64) => {
                println!("{}", jx_ir::backend::x86_64::format_f64_v8(f64::from_bits(result as u64)));
            }
            Some(Type::I32 { .. } | Type::U32 { .. } | Type::I64 { .. }) => println!("{}", result),
            _ => {
                return Err("compiled completion representation unavailable".into());
            }
        }
    }
    trace_tier("compiled",tier_trace);
    Ok(())
}

/// The weighted pin count, printed without a trailing `.0` when it is integral
/// (every static weight is), so the line reads `= 2 (22)` rather than `(22.0)`.
fn fmt_weighted(w: f64) -> String {
    if w.is_finite() && w.fract() == 0.0 && w.abs() < 1e15 {
        format!("{}", w as i64)
    } else {
        format!("{}", w)
    }
}

/// Whether any lowered function contains a print op. A program that prints
/// never reaches the completion echo, so its completion type is irrelevant
/// to whether the native run can finish.
fn program_prints(functions: &[jx_ir::ssa::braun::Function]) -> bool {
    use jx_ir::ssa::braun::Op;
    functions.iter().any(|f| {
        f.blocks
            .as_slice()
            .iter()
            .flat_map(|b| b.ops.as_slice())
            .any(|o| matches!(o, Op::Print { .. } | Op::PrintF64 { .. } | Op::PrintStr { .. }))
    })
}

/// Whether the host's completion echo can render a value of this type. Must
/// stay exactly in sync with the `match main_completion_type` at the end of
/// `run`: any type that arm rejects is a type the native path cannot finish,
/// and therefore a type this gate sends to the VM instead.
fn completion_renderable(t: &Option<jx_ir::Type>) -> bool {
    use jx_ir::Type;
    matches!(
        t,
        Some(Type::Undefined)
            | Some(Type::Null)
            | Some(Type::Bool)
            | Some(Type::F64 | Type::OrderedF64 | Type::NonNaNNonNegZeroF64)
            | Some(Type::I32 { .. } | Type::U32 { .. } | Type::I64 { .. })
    )
}

fn returns_f64(f: &jx_ir::ssa::braun::Function) -> bool {
    use jx_ir::ssa::braun::Op;
    for b in f.blocks.as_slice() {
        let ops = b.ops.as_slice();
        for o in ops {
            if let Op::Return { value } = o {
                let idx = value.0 as usize;
                if idx < b.params.len() {
                    continue;
                }
                if let Some(def) = ops.get(idx - b.params.len()) {
                    if matches!(
                        def,
                        Op::ConstFloat { .. }
                            | Op::F64Add { .. }
                            | Op::F64Sub { .. }
                            | Op::F64Mul { .. }
                            | Op::F64Div { .. }
                            | Op::F64Mod { .. }
                    ) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Print a function's SSA in a compact, deterministic textual form.
fn print_function(f: &jx_ir::ssa::braun::Function) {
    println!("fn {}{}", f.name, params_of(f));
    for b in f.blocks.as_slice() {
        println!("  block {}{}:", b.id.0, block_params_of(b));
        for op in b.ops.as_slice() {
            println!("    {}", op_name(op));
        }
        if !b.successors.is_empty() {
            let succ: Vec<String> = b.successors.iter().map(|s| s.0.to_string()).collect();
            println!("    -> {}", succ.join(", "));
        }
    }
}

fn fmt_args(args: &[jx_ir::ssa::braun::VReg]) -> String {
    if args.is_empty() {
        return String::new();
    }
    let a: Vec<String> = args.iter().map(|v| format!("%{}", v.0)).collect();
    format!(" ({})", a.join(", "))
}

fn params_of(f: &jx_ir::ssa::braun::Function) -> String {
    let names: Vec<String> = f.params.iter().map(|(n, _)| n.clone()).collect();
    format!("({})", names.join(", "))
}

fn block_params_of(b: &jx_ir::ssa::braun::Block) -> String {
    if b.params.is_empty() {
        return String::new();
    }
    let ps: Vec<String> = b
        .params
        .iter()
        .map(|(v, t)| format!("%{}:{:?}", v.0, t))
        .collect();
    format!("({})", ps.join(", "))
}

/// A short, stable name for an op — enough to read the shape of the IR.
fn op_name(op: &jx_ir::ssa::braun::Op) -> String {
    use jx_ir::ssa::braun::Op;
    match op {
        Op::ConstInt { value, .. } => format!("const {}", value),
        Op::ConstFloat { value, .. } => format!("constf {}", value),
        Op::ConstBool { value } => format!("constb {}", value),
        Op::ConstNull => "null".to_string(),
        Op::ConstUndefined => "undefined".to_string(),
        Op::ConstString { value } => format!("consts {:?}", value),
        Op::I32Add { left, right, .. } => format!("i32add %{}, %{}", left.0, right.0),
        Op::I32Sub { left, right, .. } => format!("i32sub %{}, %{}", left.0, right.0),
        Op::I32Mul { left, right, .. } => format!("i32mul %{}, %{}", left.0, right.0),
        Op::I32Div { left, right } => format!("i32div %{}, %{}", left.0, right.0),
        Op::I32Mod { left, right } => format!("i32mod %{}, %{}", left.0, right.0),
        Op::CheckedI32Add { left, right, trap } => {
            format!("checked_i32add %{}, %{} trap {}", left.0, right.0, trap.0)
        }
        Op::CheckedI32Sub { left, right, trap } => {
            format!("checked_i32sub %{}, %{} trap {}", left.0, right.0, trap.0)
        }
        Op::CheckedI32Mul { left, right, trap } => {
            format!("checked_i32mul %{}, %{} trap {}", left.0, right.0, trap.0)
        }
        Op::F64Add { left, right } => format!("f64add %{}, %{}", left.0, right.0),
        Op::F64Sub { left, right } => format!("f64sub %{}, %{}", left.0, right.0),
        Op::F64Mul { left, right } => format!("f64mul %{}, %{}", left.0, right.0),
        Op::F64Div { left, right } => format!("f64div %{}, %{}", left.0, right.0),
        Op::F64Mod { left, right } => format!("f64mod %{}, %{}", left.0, right.0),
        Op::I32Eq { left, right } => format!("i32eq %{}, %{}", left.0, right.0),
        Op::I32Ne { left, right } => format!("i32ne %{}, %{}", left.0, right.0),
        Op::I32Lt { left, right } => format!("i32lt %{}, %{}", left.0, right.0),
        Op::I32Le { left, right } => format!("i32le %{}, %{}", left.0, right.0),
        Op::I32Gt { left, right } => format!("i32gt %{}, %{}", left.0, right.0),
        Op::I32Ge { left, right } => format!("i32ge %{}, %{}", left.0, right.0),
        Op::GuardType { value, trap, .. } => format!("guard_type %{} trap {}", value.0, trap.0),
        Op::GuardShape { value, shape, trap } => {
            format!("guard_shape %{} #{} trap {}", value.0, shape.0, trap.0)
        }
        Op::GuardElemKind { value, trap, .. } => {
            format!("guard_elemkind %{} trap {}", value.0, trap.0)
        }
        Op::GuardBounds { index, length, trap } => {
            format!("guard_bounds %{} < %{} trap {}", index.0, length.0, trap.0)
        }
        Op::GuardNotNull { value, trap } => format!("guard_notnull %{} trap {}", value.0, trap.0),
        Op::GuardNotUndefined { value, trap } => {
            format!("guard_notundef %{} trap {}", value.0, trap.0)
        }
        Op::Load { object, offset, .. } => format!("load %{}+{}", object.0, offset),
        Op::PrintF64 { value } => format!("printf %{}", value.0),
        Op::PrintStr { value } => format!("prints %{}", value.0),
        Op::Store { object, offset, value, .. } => {
            format!("store %{}+{} = %{}", object.0, offset, value.0)
        }
        Op::AllocObject { shape, field_count } => {
            format!("alloc_object #{} fields={}", shape.0, field_count)
        }
        Op::AllocArray { length, .. } => format!("alloc_array len=%{}", length.0),
        Op::ArrayLength { array } => format!("array_length %{}", array.0),
        Op::Branch { cond, then, then_args, else_, else_args } => {
            let t = fmt_args(then_args);
            let e = fmt_args(else_args);
            format!("branch %{} then {}{} else {}{}", cond.0, then.0, t, else_.0, e)
        }
        Op::Jump { target, args } => {
            if args.is_empty() {
                format!("jump {}", target.0)
            } else {
                let a: Vec<String> = args.iter().map(|v| format!("%{}", v.0)).collect();
                format!("jump {} ({})", target.0, a.join(", "))
            }
        }
        Op::Return { value } => format!("return %{}", value.0),
        Op::Call { callee, args } => {
            let a: Vec<String> = args.iter().map(|v| format!("%{}", v.0)).collect();
            format!("call %{}({})", callee.0, a.join(", "))
        }
        Op::TailCall { callee, args } => {
            let a: Vec<String> = args.iter().map(|v| format!("%{}", v.0)).collect();
            format!("tailcall %{}({})", callee.0, a.join(", "))
        }
        Op::Deopt { trap, .. } => format!("deopt trap {}", trap.0),
        Op::Trap { trap_id } => format!("trap {}", trap_id.0),
        Op::OsrEntry { .. } => "osr_entry".to_string(),
        Op::OsrExit { .. } => "osr_exit".to_string(),
        other => format!("{:?}", other)
            .split_whitespace()
            .next()
            .unwrap_or("op")
            .to_string(),
    }
}

// ---------------------------------------------------------------------------
// Bool/Null print rewriting (matches node's `true`/`false`/`null`).
//
// The lowering routes every Bool- and Null-typed `print` argument through the
// integer print path (`Op::Print` → `jx_print_i64`), so jx prints `1`/`0`/`0`.
// The print builtins live in the backend, which this driver cannot edit, so the
// rewrite happens on the lowered IR instead: each such `Op::Print` is split into
// a branch that selects the literal string `true`/`false` (or, for null, an
// unconditional `null`) and prints it through the string path the lowering
// already uses for `undefined`. No allocation is introduced, so a bool print
// inside a hot loop behaves exactly as before.
// ---------------------------------------------------------------------------

/// Faithful copy of the backend's op→result-type table (its own copy is
/// private). Used to type threaded block parameters and to recognise a
/// Bool/Null-typed print argument. VRegs are block-local.
fn op_result_type(op: &jx_ir::Op) -> Option<jx_ir::Type> {
    use jx_ir::Op::*;
    Some(match op {
        ConstInt { ty, .. } | ConstFloat { ty, .. } => ty.clone(),
        ConstBool { .. } => jx_ir::Type::Bool,
        ConstNull => jx_ir::Type::Null,
        ConstUndefined => jx_ir::Type::Undefined,
        ConstString { .. } => jx_ir::Type::Latin1String,
        I32Add { ty, .. } | I32Sub { ty, .. } | I32Mul { ty, .. } => ty.clone(),
        I32Div { .. } | I32Mod { .. } => jx_ir::Type::I32 { range: None },
        CheckedI32Add { .. } | CheckedI32Sub { .. } | CheckedI32Mul { .. } => {
            jx_ir::Type::I32 { range: None }
        }
        F64Add { .. } | F64Sub { .. } | F64Mul { .. } | F64Div { .. } | F64Mod { .. } => {
            jx_ir::Type::F64
        }
        I32ToF64 { .. } => jx_ir::Type::F64,
        F64ToI32 { .. } => jx_ir::Type::I32 { range: None },
        I32Eq { .. } | I32Ne { .. } | I32Lt { .. } | I32Le { .. } | I32Gt { .. } | I32Ge { .. }
        | F64Eq { .. } | F64Lt { .. } | F64Le { .. } => jx_ir::Type::Bool,
        Load { ty, .. } => ty.clone(),
        LoadElem { ty, .. } => ty.clone(),
        Print { .. } | PrintF64 { .. } | PrintStr { .. } => jx_ir::Type::Undefined,
        FuncAddr { .. } => jx_ir::Type::I64 { range: None },
        GlobalBase => jx_ir::Type::I64 { range: None },
        AllocObject { shape, .. } => jx_ir::Type::ShapeObject(shape.0),
        AllocArray { elem_kind, .. } => jx_ir::Type::ArrayObject(*elem_kind),
        ArrayLength { .. } => jx_ir::Type::U32 { range: None },
        Call { .. } | TailCall { .. } => jx_ir::Type::JxValue,
        _ => return None,
    })
}

/// The static type of `v` as seen inside block `block_idx`: a block parameter,
/// or the result of the op that defines it. VRegs are block-local.
fn vreg_type(func: &jx_ir::Function, block_idx: usize, v: jx_ir::VReg) -> Option<jx_ir::Type> {
    let b = &func.blocks[block_idx];
    let np = b.params.len();
    let idx = v.0 as usize;
    if idx < np {
        Some(b.params[idx].1.clone())
    } else {
        b.ops.as_slice().get(idx - np).and_then(op_result_type)
    }
}

/// The blocks that branch or jump to `bi`, derived from `successors`: the
/// lowerer leaves `predecessors` empty (the backend fills it in from its own
/// RPO), and a bool/null print rewrite needs the edge a block parameter
/// arrived along.
fn preds_of(func: &jx_ir::Function, bi: usize) -> Vec<usize> {
    let id = func.blocks[bi].id;
    func.blocks
        .as_slice()
        .iter()
        .enumerate()
        .filter(|(_, b)| b.successors.contains(&id))
        .map(|(i, _)| i)
        .collect()
}

/// The argument a predecessor's terminator feeds into block `bi`'s parameter
/// `slot`. A `Jump` feeds every slot; a `Branch` feeds the slots of the edge it
/// actually takes.
fn edge_arg(func: &jx_ir::Function, pred: usize, bi: usize, slot: usize) -> Option<jx_ir::VReg> {
    let term = func.blocks[pred].ops.as_slice().last()?;
    match term {
        jx_ir::Op::Jump { target, args } if *target == func.blocks[bi].id => {
            args.get(slot).copied()
        }
        jx_ir::Op::Branch {
            then,
            then_args,
            else_,
            else_args,
            ..
        } => {
            if *then == func.blocks[bi].id {
                then_args.get(slot).copied()
            } else if *else_ == func.blocks[bi].id {
                else_args.get(slot).copied()
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Resolve `v` as seen in block `bi` to the op that defines it, following
/// predecessor edges when `v` is a block parameter. VRegs are block-local, so a
/// value that reached this block as a parameter has no defining op *in* it —
/// only along the edge that fed it, which is where the definition is found.
/// Returns the defining block's index alongside the op, so a caller that also
/// needs the block's view (a field load's object type) can re-read it there.
fn resolve_def<'a>(
    func: &'a jx_ir::Function,
    bi: usize,
    v: jx_ir::VReg,
    depth: usize,
) -> Option<(usize, &'a jx_ir::Op)> {
    if depth > 16 {
        return None;
    }
    let b = &func.blocks[bi];
    let np = b.params.len();
    let idx = v.0 as usize;
    if idx >= np {
        return b.ops.as_slice().get(idx - np).map(|op| (bi, op));
    }
    for pred in preds_of(func, bi) {
        if let Some(arg) = edge_arg(func, pred, bi, idx) {
            if let Some(found) = resolve_def(func, pred, arg, depth + 1) {
                return Some(found);
            }
        }
    }
    None
}

/// `resolve_def`'s trace, returning the *position* of the defining op rather
/// than a reference to it, so a caller that rewrites the op can index it.
/// VRegs are block-local, so a value that reached this block as a parameter is
/// defined along the edge that fed it.
fn resolve_def_at(
    func: &jx_ir::Function,
    bi: usize,
    v: jx_ir::VReg,
    depth: usize,
) -> Option<(usize, usize)> {
    if depth > 16 {
        return None;
    }
    let b = &func.blocks[bi];
    let np = b.params.len();
    let idx = v.0 as usize;
    if idx >= np {
        return Some((bi, idx - np));
    }
    for pred in preds_of(func, bi) {
        if let Some(arg) = edge_arg(func, pred, bi, idx) {
            if let Some(found) = resolve_def_at(func, pred, arg, depth + 1) {
                return Some(found);
            }
        }
    }
    None
}

/// Apply `f` to every VReg operand of `op` (its uses, not the implicit result).
/// Unlike the backend's private `visit_op_operands`, this also visits a
/// `Branch`'s condition, which that helper's duplicate match arm drops.
fn map_op_vregs(op: &mut jx_ir::Op, f: &mut dyn FnMut(&mut jx_ir::VReg)) {
    use jx_ir::Op::*;
    match op {
        ConstInt { .. } | ConstFloat { .. } | ConstBool { .. } | ConstNull | ConstUndefined
        | ConstString { .. } | AllocObject { .. } | Deopt { .. } | Trap { .. } | WithScopeExit
        | FuncAddr { .. } | GlobalBase => {}
        LoadElem { object, index, .. } => {
            f(object);
            f(index);
        }
        StoreElem { object, index, value, .. } => {
            f(object);
            f(index);
            f(value);
        }
        Print { value } | PrintF64 { value } | PrintStr { value } => f(value),
        Jump { args, .. } => {
            for a in args.iter_mut() {
                f(a);
            }
        }
        Branch { cond, then_args, else_args, .. } => {
            f(cond);
            for a in then_args.iter_mut() {
                f(a);
            }
            for a in else_args.iter_mut() {
                f(a);
            }
        }
        I32Add { left, right, .. } | I32Sub { left, right, .. } | I32Mul { left, right, .. }
        | I32And { left, right } | I32Or { left, right } | I32Xor { left, right }
        | I32Div { left, right } | I32Mod { left, right } | CheckedI32Add { left, right, .. }
        | CheckedI32Sub { left, right, .. } | CheckedI32Mul { left, right, .. }
        | F64Add { left, right } | F64Sub { left, right } | F64Mul { left, right }
        | F64Div { left, right } | F64Mod { left, right } | I32Eq { left, right }
        | I32Ne { left, right }
        | I32Lt { left, right } | I32Le { left, right } | I32Gt { left, right }
        | I32Ge { left, right } | F64Eq { left, right } | F64Lt { left, right }
        | F64Le { left, right } => {
            f(left);
            f(right);
        }
        GuardType { value, .. } | GuardShape { value, .. } | GuardElemKind { value, .. }
        | GuardNotNull { value, .. } | GuardNotUndefined { value, .. } | I32ToF64 { value }
        | F64ToI32 { value } | I32Wrap { value }
        | I32ShlImm { value, .. } | I32SarImm { value, .. } | I32ShrUImm { value, .. } => f(value),
        GuardBounds { index, length, .. } => {
            f(index);
            f(length);
        }
        Load { object, .. } | ArrayLength { array: object } | WithScopeEnter { object }
        | ProtoMutate { object } => f(object),
        Store { object, value, .. } | WithScopeSet { name: object, value } => {
            f(object);
            f(value);
        }
        AllocArray { length, .. } => f(length),
        Return { value } => f(value),
        OsrEntry { frame } | OsrExit { frame } => f(frame),
        WithScopeGet { name } => f(name),
        Call { callee, args } | TailCall { callee, args } => {
            f(callee);
            for a in args.iter_mut() {
                f(a);
            }
        }
        ProxyCreate { target, handler } => {
            f(target);
            f(handler);
        }
        ProxyGet { proxy, key, receiver } => {
            f(proxy);
            f(key);
            f(receiver);
        }
        ProxySet { proxy, key, value, receiver } => {
            f(proxy);
            f(key);
            f(value);
            f(receiver);
        }
        ProxyHas { proxy, key } | ProxyDelete { proxy, key } => {
            f(proxy);
            f(key);
        }
        ProxyOwnKeys { proxy } | ProxyGetPrototypeOf { proxy } | ProxyIsExtensible { proxy }
        | ProxyPreventExtensions { proxy } => f(proxy),
        ProxySetPrototypeOf { proxy, proto } => {
            f(proxy);
            f(proto);
        }
        ProxyApply { proxy, this_arg, args } => {
            f(proxy);
            f(this_arg);
            f(args);
        }
        ProxyConstruct { proxy, args, new_target } => {
            f(proxy);
            f(args);
            f(new_target);
        }
    }
}

/// Build a block in `region` with the given params, ops and successors.
fn make_block(
    bid: jx_ir::BId,
    region: &mut jx_ir::Region,
    params: Vec<(jx_ir::VReg, jx_ir::Type)>,
    ops: Vec<jx_ir::Op>,
    successors: Vec<jx_ir::BId>,
    loop_depth: u32,
    loop_header: Option<jx_ir::BId>,
) -> jx_ir::Block {
    let mut b = jx_ir::Block::new(bid, region);
    b.params = params;
    for op in ops {
        b.ops.push(op);
    }
    b.successors = successors;
    b.loop_depth = loop_depth;
    b.loop_header = loop_header;
    b
}

/// The scalar a `print` argument denotes when the lowering routed it through
/// the integer path but node renders a literal: a `Bool` prints `true`/`false`,
/// a `Null` prints `null`, an `Undefined` prints `undefined`. The lowerer emits
/// the literal itself for the direct, field, element, parameter and
/// call-return forms; only the forms it cannot type (a global captured through
/// a function) reach this rewrite.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ScalarKind {
    Bool,
    Null,
    Undefined,
}

/// True when `object` (a VReg in `func`'s block `bi`) is, or traces through
/// predecessor edges to, the `Op::GlobalBase` that addresses the shared
/// globals area. A `Load`/`Store` off such a base is a global slot access.
fn is_global_base(func: &jx_ir::Function, bi: usize, object: jx_ir::VReg) -> bool {
    matches!(
        resolve_def(func, bi, object, 0).map(|(_, o)| o),
        Some(jx_ir::Op::GlobalBase)
    )
}

/// The scalar kind stored into the global slot at byte `offset`, traced from
/// the `Store` ops that write it. A global's slot is typed `JxValue` (the
/// lowerer's `slot_type` collapses Bool/Null/Undefined to it), so the `Load` a
/// function reads carries no scalar type — but the initialising store's *value*
/// does. Every store to the slot must agree on one kind; a conflicting or
/// untraceable store makes the global genuinely dynamic, so the answer is
/// `None` and the print keeps the integer path (never a wrong literal).
fn global_store_kind(
    functions: &[jx_ir::Function],
    shapes: &[jx_ir::lower::ShapeInfo],
    offset: u32,
    depth: usize,
) -> Option<ScalarKind> {
    let mut joined: Option<ScalarKind> = None;
    let mut any = false;
    for f in functions {
        for (bi, b) in f.blocks.as_slice().iter().enumerate() {
            for op in b.ops.as_slice() {
                let (object, off, value) = match op {
                    jx_ir::Op::Store {
                        object,
                        offset,
                        value,
                        ..
                    } => (*object, *offset, *value),
                    _ => continue,
                };
                if off != offset || !is_global_base(f, bi, object) {
                    continue;
                }
                any = true;
                let k = static_kind(functions, shapes, f, bi, value, depth)?;
                joined = Some(match joined {
                    None => k,
                    Some(prev) if prev == k => prev,
                    Some(_) => return None,
                });
            }
        }
    }
    if any {
        joined
    } else {
        None
    }
}

/// Rewrite every Bool-, Null- and Undefined-typed `print` across `functions` to
/// print the node-style literal. One print is transformed per iteration and the
/// function is re-scanned, so each transform is independent of the others.
///
/// The *last* matching print is transformed first. A transform splits its block
/// and moves every op after the print into a fresh continuation, renumbering
/// them; transforming the last print first means each later transform still
/// sees the ops that defined its argument exactly as the lowerer emitted them,
/// so `print_arg_kind`'s traces (a field load's shape, a call's `FuncAddr`)
/// keep working for every print in the block. Transforming the first print
/// first would leave the second one in the continuation, where its argument's
/// defining op is a block parameter and the trace bails.
///
/// Returns the `FId`s of the functions it rewrote. Each of those now carries
/// extra block parameters — the values the tail still needs, threaded through
/// the new arm and continuation blocks — and that is exactly the shape
/// `opt::escape::promote` must not be handed: promoting a non-escaping
/// allocation whose pointer is threaded across the new edges produces a
/// type-broken function (`run`'s dump of `var o={n:null}; print(o.n);
/// print(o.n);` shows `jump 4 (%2)` handing the *field's* `null` constant to a
/// parameter still typed `ShapeObject(1)`, and the emitted `guard_shape`
/// dereferences address 0 — a SIGSEGV in memory and in an image alike). The
/// caller therefore keeps the alloca path for those functions (see the
/// `sroa_ok` guard at each promotion site); the backend's alloca path is the
/// correctness floor, so nothing about the answer changes.
fn rewrite_bool_null_prints(
    functions: &mut [jx_ir::Function],
    shapes: &[jx_ir::lower::ShapeInfo],
    region: &mut jx_ir::Region,
) -> std::collections::HashSet<u32> {
    let mut touched: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for i in 0..functions.len() {
        let mut hit = false;
        while let Some((bi, p, kind)) = find_bool_null_print(functions, shapes, i) {
            transform_bool_null_print(&mut functions[i], region, bi, p, kind);
            hit = true;
        }
        if hit {
            touched.insert(functions[i].id.0);
        }
    }
    touched
}

/// The last `Op::Print` in function `i` whose argument is statically a Bool,
/// Null or Undefined, as `(block index, op index, kind)`.
fn find_bool_null_print(
    functions: &[jx_ir::Function],
    shapes: &[jx_ir::lower::ShapeInfo],
    i: usize,
) -> Option<(usize, usize, ScalarKind)> {
    let func = &functions[i];
    let mut found: Option<(usize, usize, ScalarKind)> = None;
    for (bi, block) in func.blocks.as_slice().iter().enumerate() {
        for (oi, op) in block.ops.as_slice().iter().enumerate() {
            if let jx_ir::Op::Print { value } = op {
                if let Some(kind) = print_arg_kind(functions, shapes, func, bi, *value) {
                    found = Some((bi, oi, kind));
                }
            }
        }
    }
    found
}

/// Is the print argument `value` (a VReg in `func`'s block `bi`) statically a
/// Bool, Null or Undefined? A direct Bool/Null/Undefined type is recognised
/// immediately. A value the lowering typed `JxValue` is resolved by tracing
/// its defining op: an object field load reads the shape's recorded field type
/// (the lowering collapses non-float fields to `JxValue` but still records the
/// real type), an array *element* load reads the element's own type and then
/// the same shape table, a global read traces what was stored into its slot
/// (the slot is `JxValue`), and a call reads the callee's return type —
/// recursively, so a bool that crosses two call levels is still recognised.
/// The receiver's shape is itself traced (`static_shape_of`), because an
/// element load reaches a following `.f` through the bounds-check merge block,
/// whose parameter is typed `JxValue`.
fn print_arg_kind(
    functions: &[jx_ir::Function],
    shapes: &[jx_ir::lower::ShapeInfo],
    func: &jx_ir::Function,
    bi: usize,
    value: jx_ir::VReg,
) -> Option<ScalarKind> {
    static_kind(functions, shapes, func, bi, value, 0)
}

/// The recursion bound for the cross-function traces below. A bool that
/// crosses a call boundary is traced once per level; the bound only stops a
/// cycle (mutual recursion) from tracing forever.
const KIND_DEPTH: usize = 8;

/// `print_arg_kind`'s trace, shared by `return_kind` so a call's return value
/// is resolved by exactly the same rules as a direct print argument.
fn static_kind(
    functions: &[jx_ir::Function],
    shapes: &[jx_ir::lower::ShapeInfo],
    func: &jx_ir::Function,
    bi: usize,
    value: jx_ir::VReg,
    depth: usize,
) -> Option<ScalarKind> {
    if depth > KIND_DEPTH {
        return None;
    }
    match vreg_type(func, bi, value) {
        Some(jx_ir::Type::Bool) => return Some(ScalarKind::Bool),
        Some(jx_ir::Type::Null) => return Some(ScalarKind::Null),
        Some(jx_ir::Type::Undefined) => return Some(ScalarKind::Undefined),
        _ => {}
    }
    // The op that defined the argument, followed through predecessor edges
    // when it reached this block as a parameter (a merge, or a continuation
    // the rewrite itself built).
    let (dbi, def) = resolve_def(func, bi, value, 0)?;
    match def {
        // A field load: the receiver's shape records the field's real type.
        jx_ir::Op::Load { object, offset, .. } => {
            // A global read: the slot is typed `JxValue`, so the load carries
            // no scalar type — trace what was stored into the slot instead.
            if is_global_base(func, dbi, *object) {
                return global_store_kind(functions, shapes, *offset, depth + 1);
            }
            let sid = static_shape_of(functions, shapes, func, dbi, *object, depth)?;
            let slot = (offset / 8).saturating_sub(1) as usize;
            let shape = shapes.iter().find(|s| s.id.0 == sid)?;
            match shape.field_tys.get(slot).cloned().flatten()? {
                jx_ir::Type::Bool => Some(ScalarKind::Bool),
                jx_ir::Type::Null => Some(ScalarKind::Null),
                jx_ir::Type::Undefined => Some(ScalarKind::Undefined),
                _ => None,
            }
        }
        // An element load: the element's own type, when the lowering carried
        // it (an object element carries its shape, and the field trace above
        // then applies to a following `.f`).
        jx_ir::Op::LoadElem { ty, .. } => match ty {
            jx_ir::Type::Bool => Some(ScalarKind::Bool),
            jx_ir::Type::Null => Some(ScalarKind::Null),
            jx_ir::Type::Undefined => Some(ScalarKind::Undefined),
            _ => None,
        },
        // A call: the callee's return type. The callee is a `FuncAddr` result
        // or the code loaded out of a closure cell (`load <cell>+8`), which may
        // be a block parameter here.
        jx_ir::Op::Call { callee, .. } | jx_ir::Op::TailCall { callee, .. } => {
            let fid = match resolve_callee_fid_driver(functions, func, dbi, *callee, depth) {
                Some(f) => f,
                None => return None,
            };
            return_kind(functions, shapes, fid, depth + 1)
        }
        _ => None,
    }
}

/// The shape id of the object `value` denotes, traced through the ops that
/// produced it: a direct `ShapeObject` type, an array element load carrying
/// the element's shape, a field load reading the receiver shape's recorded
/// field shape, an object allocation, or a call whose callee returns a shaped
/// object. `None` when nothing in the IR proves a shape.
fn static_shape_of(
    functions: &[jx_ir::Function],
    shapes: &[jx_ir::lower::ShapeInfo],
    func: &jx_ir::Function,
    bi: usize,
    value: jx_ir::VReg,
    depth: usize,
) -> Option<u16> {
    if depth > KIND_DEPTH {
        return None;
    }
    if let Some(jx_ir::Type::ShapeObject(sid)) = vreg_type(func, bi, value) {
        return Some(sid);
    }
    let (dbi, def) = resolve_def(func, bi, value, 0)?;
    match def {
        jx_ir::Op::LoadElem { ty, .. } => match ty {
            jx_ir::Type::ShapeObject(sid) => Some(*sid),
            _ => None,
        },
        jx_ir::Op::AllocObject { shape, .. } => Some(shape.0),
        // A field holding an object: the receiver's shape records which.
        jx_ir::Op::Load { object, offset, .. } => {
            let sid = static_shape_of(functions, shapes, func, dbi, *object, depth + 1)?;
            let slot = (offset / 8).saturating_sub(1) as usize;
            shapes
                .iter()
                .find(|s| s.id.0 == sid)?
                .field_shapes
                .get(slot)
                .cloned()
                .flatten()
                .map(|s| s.0)
        }
        jx_ir::Op::Call { callee, .. } | jx_ir::Op::TailCall { callee, .. } => {
            let fid = match resolve_def(func, dbi, *callee, 0) {
                Some((_, jx_ir::Op::FuncAddr { fid })) => *fid,
                _ => return None,
            };
            match simple_return_type(functions, fid) {
                Some(jx_ir::Type::ShapeObject(sid)) => Some(sid),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The Bool/Null kind every `Return` in function `fid` yields, when they all
/// agree on one. `None` when any return yields something else — a function
/// that answers a bool on one path and a number on another must keep the
/// integer print — or when a return's kind cannot be traced.
fn return_kind(
    functions: &[jx_ir::Function],
    shapes: &[jx_ir::lower::ShapeInfo],
    fid: jx_ir::FId,
    depth: usize,
) -> Option<ScalarKind> {
    let idx = (fid.0 as usize).checked_sub(1)?;
    let f = functions.get(idx)?;
    let mut joined: Option<ScalarKind> = None;
    let mut any = false;
    for (bi, block) in f.blocks.as_slice().iter().enumerate() {
        for op in block.ops.as_slice() {
            if let jx_ir::Op::Return { value } = op {
                any = true;
                let k = static_kind(functions, shapes, f, bi, *value, depth)?;
                joined = Some(match joined {
                    None => k,
                    Some(prev) if prev == k => prev,
                    Some(_) => return None,
                });
            }
        }
    }
    if any {
        joined
    } else {
        None
    }
}

/// The join of every `Return` value's static type in function `fid`. `<main>` is
/// `FId(1)` at index 0, so a function's index is `fid - 1`.
fn simple_return_type(functions: &[jx_ir::Function], fid: jx_ir::FId) -> Option<jx_ir::Type> {
    let idx = (fid.0 as usize).checked_sub(1)?;
    let f = functions.get(idx)?;
    let mut joined: Option<jx_ir::Type> = None;
    for (bi, block) in f.blocks.as_slice().iter().enumerate() {
        for op in block.ops.as_slice() {
            if let jx_ir::Op::Return { value } = op {
                let ty = vreg_type(f, bi, *value).unwrap_or(jx_ir::Type::JxValue);
                joined = Some(match joined {
                    None => ty,
                    Some(j) => j.join(&ty),
                });
            }
        }
    }
    joined
}

/// Split block `bi` at the Bool/Null/Undefined `Op::Print` in op slot `p`:
///   * the block keeps its ops before the print and ends in a `Branch` (bool)
///     or `Jump` (null/undefined);
///   * fresh arm block(s) print the literal `true`/`false`, `null` or
///     `undefined` and rejoin;
///   * a fresh continuation block holds the ops that followed the print, with
///     their VReg references renumbered and any pre-print values they still use
///     threaded through as block parameters.
fn transform_bool_null_print(
    func: &mut jx_ir::Function,
    region: &mut jx_ir::Region,
    bi: usize,
    p: usize,
    kind: ScalarKind,
) {
    let np = func.blocks[bi].params.len();
    let b_params: Vec<(jx_ir::VReg, jx_ir::Type)> = func.blocks[bi].params.clone();
    let b_succ: Vec<jx_ir::BId> = func.blocks[bi].successors.clone();
    let b_loop_depth = func.blocks[bi].loop_depth;
    let b_loop_header = func.blocks[bi].loop_header;
    let ops: Vec<jx_ir::Op> = func.blocks[bi].ops.as_slice().to_vec();

    let print_val = match &ops[p] {
        jx_ir::Op::Print { value } => *value,
        _ => return,
    };

    // The ops that followed the print (its terminator is the last of them).
    let mut tail_ops: Vec<jx_ir::Op> = ops[p + 1..].to_vec();

    // Which pre-print results the tail still references (threaded through the
    // new blocks), and whether it references the print's own Undefined result.
    let mut live_pre: Vec<u32> = Vec::new();
    let mut has_undef = false;
    for op in &mut tail_ops {
        map_op_vregs(op, &mut |v: &mut jx_ir::VReg| {
            let vv = v.0 as usize;
            if (np..np + p).contains(&vv) {
                if !live_pre.contains(&(vv as u32)) {
                    live_pre.push(vv as u32);
                }
            } else if vv == np + p {
                has_undef = true;
            }
        });
    }
    live_pre.sort_unstable();
    let l = live_pre.len();

    // Continuation params: the block's own params, then the threaded values.
    // A threaded value keeps its *index* in the continuation's parameter list
    // but must be renumbered to that index: the arms clone `cont_params`, so a
    // stale VReg here would collide with the arm's own first op result (the
    // `ConstString` at `np2`) and leave the real parameter undefined.
    let mut cont_params: Vec<(jx_ir::VReg, jx_ir::Type)> = b_params.clone();
    for (j, &v) in live_pre.iter().enumerate() {
        let def_op = &ops[v as usize - np];
        // A threaded function keeps a function type: `op_result_type` types a
        // `FuncAddr` as `I64` (a bare code address), which the backend's print
        // path would render as a raw pointer. Typing it `FunctionObject` lets a
        // `print` that follows the rewritten scalar print name the function,
        // while a call still resolves it through the defining op (the call path
        // never consults this type).
        let ty = if matches!(def_op, jx_ir::Op::FuncAddr { .. }) {
            jx_ir::Type::FunctionObject(jx_ir::FunctionTarget::Unknown)
        } else {
            op_result_type(def_op).unwrap_or(jx_ir::Type::JxValue)
        };
        cont_params.push((jx_ir::VReg((np + j) as u32), ty));
    }
    let np2 = cont_params.len();

    // Renumber the tail's VRegs into the continuation's numbering.
    let shift_tail: i64 = if has_undef {
        l as i64 - p as i64
    } else {
        l as i64 - p as i64 - 1
    };
    let undef_vreg = (np + l) as u32;
    for op in &mut tail_ops {
        map_op_vregs(op, &mut |v: &mut jx_ir::VReg| {
            let vv = v.0 as usize;
            if vv < np {
                // block parameter: same index in the continuation
            } else if vv < np + p {
                let pos = live_pre.iter().position(|&x| x as usize == vv).unwrap();
                *v = jx_ir::VReg((np + pos) as u32);
            } else if vv == np + p {
                *v = jx_ir::VReg(undef_vreg);
            } else {
                *v = jx_ir::VReg((vv as i64 + shift_tail) as u32);
            }
        });
    }

    // Fresh block ids (the backend derives its own RPO from `entry`+successors,
    // so only id uniqueness matters here).
    let max_bid = func
        .blocks
        .as_slice()
        .iter()
        .map(|b| b.id.0)
        .max()
        .unwrap_or(0);
    let cont_bid = jx_ir::BId(max_bid + 1);
    let arm1_bid = jx_ir::BId(max_bid + 2);
    let arm2_bid = jx_ir::BId(max_bid + 3);

    // Args feeding the continuation's params from the split block, and the
    // pass-through args an arm forwards to the continuation.
    let feed_args: Vec<jx_ir::VReg> = (0..np as u32)
        .map(jx_ir::VReg)
        .chain(live_pre.iter().map(|&v| jx_ir::VReg(v)))
        .collect();
    let pass_args: Vec<jx_ir::VReg> = (0..np2 as u32).map(jx_ir::VReg).collect();

    // Continuation block: an Undefined prefix if the print result is used, then
    // the renumbered tail.
    let mut cont_ops: Vec<jx_ir::Op> = Vec::new();
    if has_undef {
        cont_ops.push(jx_ir::Op::ConstUndefined);
    }
    cont_ops.extend(tail_ops);
    let cont = make_block(
        cont_bid,
        region,
        cont_params.clone(),
        cont_ops,
        b_succ.clone(),
        b_loop_depth,
        b_loop_header,
    );

    // Arm block(s): print the literal string, then rejoin the continuation.
    let str_vreg = jx_ir::VReg(np2 as u32);
    let (b_term, arms): (jx_ir::Op, Vec<jx_ir::Block>) = match kind {
        ScalarKind::Bool => {
            let t = make_block(
                arm1_bid,
                region,
                cont_params.clone(),
                vec![
                    jx_ir::Op::ConstString { value: "true".to_string() },
                    jx_ir::Op::PrintStr { value: str_vreg },
                    jx_ir::Op::Jump { target: cont_bid, args: pass_args.clone() },
                ],
                vec![cont_bid],
                b_loop_depth,
                b_loop_header,
            );
            let e = make_block(
                arm2_bid,
                region,
                cont_params.clone(),
                vec![
                    jx_ir::Op::ConstString { value: "false".to_string() },
                    jx_ir::Op::PrintStr { value: str_vreg },
                    jx_ir::Op::Jump { target: cont_bid, args: pass_args.clone() },
                ],
                vec![cont_bid],
                b_loop_depth,
                b_loop_header,
            );
            (
                jx_ir::Op::Branch {
                    cond: print_val,
                    then: arm1_bid,
                    then_args: feed_args.clone(),
                    else_: arm2_bid,
                    else_args: feed_args,
                },
                vec![t, e],
            )
        }
        // Null and undefined are unconditional: a single arm prints the literal
        // and rejoins. They differ only in the string.
        ScalarKind::Null | ScalarKind::Undefined => {
            let lit = if kind == ScalarKind::Null {
                "null"
            } else {
                "undefined"
            };
            let n = make_block(
                arm1_bid,
                region,
                cont_params.clone(),
                vec![
                    jx_ir::Op::ConstString { value: lit.to_string() },
                    jx_ir::Op::PrintStr { value: str_vreg },
                    jx_ir::Op::Jump { target: cont_bid, args: pass_args.clone() },
                ],
                vec![cont_bid],
                b_loop_depth,
                b_loop_header,
            );
            (
                jx_ir::Op::Jump { target: arm1_bid, args: feed_args },
                vec![n],
            )
        }
    };

    // Rewrite the split block: keep its ops before the print, end in the new
    // terminator.
    let mut b_new_ops: Vec<jx_ir::Op> = ops[0..p].to_vec();
    b_new_ops.push(b_term);
    let b_new_succ: Vec<jx_ir::BId> = if kind == ScalarKind::Bool {
        vec![arm1_bid, arm2_bid]
    } else {
        vec![arm1_bid]
    };

    {
        let b = &mut func.blocks[bi];
        let mut new_arena = jx_ir::ArenaVec::new(region);
        for op in b_new_ops {
            new_arena.push(op);
        }
        b.ops = new_arena;
        b.successors = b_new_succ;
    }
    func.blocks.push(cont);
    for arm in arms {
        func.blocks.push(arm);
    }
}

// ---------------------------------------------------------------------------
// Object, array and function printing (matches node's `console.log`).
//
// The lowering routes a `print` whose argument is an object, an array or a
// function through `Op::Print`, whose host side renders the raw register as an
// integer — so the value printed was a heap pointer, which is both wrong and
// different on every run. The backend now recognises those arguments and calls
// `jx_print_obj`/`jx_print_func`; this half publishes what those helpers need
// that only the driver knows (the shape table's field names, the function
// names, each function's return rendering code) and retypes the loads whose
// static type the lowering had to widen to `JxValue`.
// ---------------------------------------------------------------------------

/// Build the print table from the lowered program.
///
/// The field *names* and each shape's class-instance prefix (`Point { x: 1 }`,
/// see `shape_ctor_names`) come from here: how a field or element is rendered
/// is per-allocation, because two literals with the same field names share one
/// shape whatever they hold (`{a:1}` and `{a:"s"}` are both shape 1), so the
/// backend derives the codes from each allocation's own stores instead.
fn build_print_table(
    functions: &[jx_ir::Function],
    shapes: &[jx_ir::lower::ShapeInfo],
    var_names: &std::collections::HashMap<u32, String>,
) -> jx_ir::backend::x86_64::JxPrintTable {
    use jx_ir::backend::x86_64::JxPrintShape;

    let max_shape = shapes.iter().map(|s| s.id.0).max().unwrap_or(0) as usize;
    let mut names: Vec<Vec<String>> = vec![Vec::new(); max_shape + 1];
    for s in shapes {
        let i = s.id.0 as usize;
        if i < names.len() {
            names[i] = s.field_names.clone();
        }
    }
    // The class-instance prefix each shape prints with (node's `Point { x: 1 }`).
    let ctors = shape_ctor_names(functions, shapes, var_names);

    let max_fid = functions.iter().map(|f| f.id.0).max().unwrap_or(1) as usize;
    let mut funcs: Vec<String> = vec![String::new(); max_fid.max(1)];
    for f in functions {
        let idx = (f.id.0 as usize).saturating_sub(1);
        if idx < funcs.len() {
            funcs[idx] = f.name.clone();
        }
    }

    // Each function's return rendering code. A `Call`'s own result type is
    // `JxValue`, so the backend reads it from here; the fixed point lets a
    // return that is itself a call be traced one level further per iteration.
    // `PK_FUNC` marks a function that hands back a function (a closure), and
    // `ret_fids` records which one, so a call whose callee is itself a call
    // result can be resolved.
    let mut rets: Vec<u8> = vec![jx_ir::backend::x86_64::PK_UNKNOWN; max_fid.max(1)];
    let mut ret_fids: Vec<i64> = vec![-1; max_fid.max(1)];
    for _ in 0..4 {
        let mut changed = false;
        for f in functions {
            let idx = (f.id.0 as usize).saturating_sub(1);
            if idx >= rets.len() {
                continue;
            }
            let mut joined: Option<u8> = None;
            let mut any = false;
            // The single `fid` every `FuncAddr` return denotes, when they all
            // agree — the closure's inner function.
            let mut ret_fid: Option<i64> = None;
            let mut ret_fid_conflict = false;
            for (bi, b) in f.blocks.as_slice().iter().enumerate() {
                for op in b.ops.as_slice() {
                    if let jx_ir::Op::Return { value } = op {
                        any = true;
                        let k = return_kind_code(functions, shapes, &rets, f, bi, *value, 0);
                        joined = Some(join_ret(joined, k));
                        // A bare `FuncAddr` return, or a closure *cell* return
                        // (the factory hands back `[code, env]`): either names
                        // the function this one returns, so a call whose callee
                        // is this call's result can be resolved.
                        let rf = returned_func_fid(f, bi, *value)
                            .or_else(|| returned_closure_fid(f, bi, *value));
                        if let Some(fid) = rf {
                            match ret_fid {
                                None => ret_fid = Some(fid),
                                Some(p) if p == fid => {}
                                Some(_) => ret_fid_conflict = true,
                            }
                        }
                    }
                }
            }
            let k = if any {
                joined.unwrap_or(jx_ir::backend::x86_64::PK_UNKNOWN)
            } else {
                jx_ir::backend::x86_64::PK_UNKNOWN
            };
            if rets[idx] != k {
                rets[idx] = k;
                changed = true;
            }
            let rf = if ret_fid_conflict { -1 } else { ret_fid.unwrap_or(-1) };
            if ret_fids[idx] != rf {
                ret_fids[idx] = rf;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let shapes_out: Vec<JxPrintShape> = (0..names.len())
        .map(|i| JxPrintShape {
            names: names[i].clone(),
            ctor: ctors.get(i).cloned().flatten(),
        })
        .collect();
    jx_ir::backend::x86_64::JxPrintTable {
        shapes: shapes_out,
        funcs,
        rets,
        ret_fids,
    }
}

/// The constructor name node's printer puts before a class instance's brace.
///
/// The lowering already knows it: `ShapeInfo::name` is the class's own name for
/// an instance shape, `"Object"` for an object literal, `$…` for an engine
/// shape (`$closure`, `$proxy`, `$descriptor`). A class *expression* that is
/// anonymous in the source (`const A = class { w = 2 }`) is the one gap: the
/// lowering binds it under a synthetic `$class<N>` and records no name, so
/// `ShapeInfo::name` is empty there. node answers that case by inference
/// (`SetFunctionName`: an anonymous class expression takes the name of the
/// variable it initialises), which `inferred_var_names` already computes for
/// the *function* print helper — the same traversal, the same `fid` space.
///
/// The shape reaches its constructor through the receiver parameter the class
/// lowering types with the shape (`("this", ShapeObject(sid))`, set from
/// `PendingFn::recv_shape`), so the name is looked up rather than guessed.
///
/// Every case that is not exactly attributable answers `None`, which the
/// renderer prints as the plain `{ … }` form: an engine or literal shape, a
/// shape with more than one anonymous receiver function, and a class
/// expression nothing names. A name is never inferred from the IR body — a
/// class constructor and an object-literal method are indistinguishable there
/// (`queue_method` serves both), and guessing would print `m { m: … }` for a
/// plain `{ m() {} }`.
fn shape_ctor_names(
    functions: &[jx_ir::Function],
    shapes: &[jx_ir::lower::ShapeInfo],
    var_names: &std::collections::HashMap<u32, String>,
) -> Vec<Option<String>> {
    let max_shape = shapes.iter().map(|s| s.id.0).max().unwrap_or(0) as usize;
    let mut ctors: Vec<Option<String>> = vec![None; max_shape + 1];

    // `sid -> the one anonymous function whose receiver is `sid``, or `None`
    // when there is more than one (an ambiguous shape never names itself).
    let mut anon_ctor: std::collections::HashMap<u16, Option<u32>> =
        std::collections::HashMap::new();
    for f in functions {
        let Some((pname, jx_ir::Type::ShapeObject(sid))) = f.params.first() else {
            continue;
        };
        if pname.as_str() != "this" || !(f.name.is_empty() || f.name == "<anonymous>") {
            continue;
        }
        let slot = anon_ctor.entry(*sid).or_insert(Some(f.id.0));
        if *slot != Some(f.id.0) {
            *slot = None;
        }
    }

    for s in shapes {
        let i = s.id.0 as usize;
        if i >= ctors.len() {
            continue;
        }
        ctors[i] = match s.name.as_str() {
            // An anonymous class expression: node's own inference, when the
            // traversal recovered it.
            "" => anon_ctor
                .get(&s.id.0)
                .copied()
                .flatten()
                .and_then(|fid| var_names.get(&fid).cloned())
                .filter(|n| !n.is_empty()),
            // The lowering's marker for an object literal, and every engine
            // shape. Neither is a class instance.
            "Object" => None,
            n if n.starts_with('$') => None,
            n => Some(n.to_string()),
        };
    }
    ctors
}

/// The `fid` a `Return` value denotes when it is a `FuncAddr`, else `None`.
fn returned_func_fid(f: &jx_ir::Function, bi: usize, value: jx_ir::VReg) -> Option<i64> {
    match resolve_def(f, bi, value, 0).map(|(_, o)| o) {
        Some(jx_ir::Op::FuncAddr { fid }) => Some(fid.0 as i64),
        _ => None,
    }
}

/// The `fid` of the function a closure *cell* wraps, when `value` is the cell a
/// function returns. A cell is `[code, env]`; the `FuncAddr` stored at its
/// offset 8 is the wrapped function's code, so its `fid` is the answer. This is
/// what lets a call whose callee is a factory's *result* (`let f = mk(…); f()`)
/// be resolved: the cell is allocated inside the factory, so no `FuncAddr` is
/// visible at the call site — only the return table knows which function the
/// factory handed back.
fn returned_closure_fid(f: &jx_ir::Function, bi: usize, value: jx_ir::VReg) -> Option<i64> {
    // The return value must be the cell allocation itself, defined in this
    // block (the common shape: `return <the AllocObject>`).
    let (dbi, def) = resolve_def(f, bi, value, 0)?;
    if !matches!(def, jx_ir::Op::AllocObject { .. }) || dbi != bi {
        return None;
    }
    for op in f.blocks[bi].ops.as_slice() {
        if let jx_ir::Op::Store {
            object,
            offset: 8,
            value: sv,
            ..
        } = op
        {
            if *object == value {
                if let Some((_, jx_ir::Op::FuncAddr { fid })) = resolve_def(f, bi, *sv, 0) {
                    return Some(fid.0 as i64);
                }
            }
        }
    }
    None
}

/// Resolve a call's callee `VReg` to the `FId` it denotes, following the shapes
/// a callee takes when the target is a closure. A direct `FuncAddr` answers
/// immediately; a closure is called through the code loaded out of its cell
/// (`load <cell>+8`), and the cell is either allocated inline (its `FuncAddr`
/// store is visible) or is itself a call result (the factory's return, resolved
/// through `returned_closure_fid`). This mirrors the backend's
/// `resolve_callee_fid` so the driver's Bool/Null rewrite sees a closure return
/// exactly as the backend's object/function routing does.
fn resolve_callee_fid_driver(
    functions: &[jx_ir::Function],
    func: &jx_ir::Function,
    bi: usize,
    callee: jx_ir::VReg,
    depth: usize,
) -> Option<jx_ir::FId> {
    if depth > KIND_DEPTH {
        return None;
    }
    if let Some((_, jx_ir::Op::FuncAddr { fid })) = resolve_def(func, bi, callee, 0) {
        return Some(*fid);
    }
    let (dbi, def) = resolve_def(func, bi, callee, 0)?;
    match def {
        // The callee is the code loaded out of a closure cell (`load <cell>+8`).
        jx_ir::Op::Load {
            object,
            offset: 8,
            ..
        } => {
            let (cbi, cdef) = resolve_def(func, dbi, *object, 0)?;
            match cdef {
                // An inline cell: the `FuncAddr` stored at its offset 8.
                jx_ir::Op::AllocObject { .. } => {
                    for op in func.blocks[cbi].ops.as_slice() {
                        if let jx_ir::Op::Store {
                            object: so,
                            offset: 8,
                            value,
                            ..
                        } = op
                        {
                            if *so == *object {
                                if let Some((_, jx_ir::Op::FuncAddr { fid })) =
                                    resolve_def(func, cbi, *value, 0)
                                {
                                    return Some(*fid);
                                }
                            }
                        }
                    }
                    None
                }
                // A cell that is itself a call result — the value a factory
                // handed back (`let f = mk(…); f()`).
                jx_ir::Op::Call { callee: inner, .. }
                | jx_ir::Op::TailCall { callee: inner, .. } => {
                    returned_func_of_call(functions, func, cbi, *inner, depth)
                }
                _ => None,
            }
        }
        // The callee is itself a call result — the function a factory handed
        // back directly (`outer()()` where `outer` returns a bare function,
        // e.g. one that captures only a global and so needs no env cell). The
        // backend resolves this same shape through `ret_fids`.
        jx_ir::Op::Call { callee: inner, .. } | jx_ir::Op::TailCall { callee: inner, .. } => {
            returned_func_of_call(functions, func, dbi, *inner, depth)
        }
        _ => None,
    }
}

/// The `FId` of the function a call returns, for a callee that is itself a call
/// result. Resolves the producing call's callee, then the function that call
/// hands back — a bare `FuncAddr` (a function capturing only globals) or a
/// closure cell (`returned_closure_fid`). Mirrors how `build_print_table` fills
/// `ret_fids`, so the driver's Bool/Null/Undefined trace sees a
/// factory-returned closure exactly as the backend's object routing does.
fn returned_func_of_call(
    functions: &[jx_ir::Function],
    func: &jx_ir::Function,
    bi: usize,
    inner: jx_ir::VReg,
    depth: usize,
) -> Option<jx_ir::FId> {
    let inner_fid = resolve_callee_fid_driver(functions, func, bi, inner, depth + 1)?;
    let inner_fn = functions.get((inner_fid.0 as usize).checked_sub(1)?)?;
    for (rbi, rb) in inner_fn.blocks.as_slice().iter().enumerate() {
        for op in rb.ops.as_slice() {
            if let jx_ir::Op::Return { value } = op {
                let rf = returned_func_fid(inner_fn, rbi, *value)
                    .or_else(|| returned_closure_fid(inner_fn, rbi, *value));
                if let Some(fid) = rf {
                    return Some(jx_ir::FId(fid as u32));
                }
            }
        }
    }
    None
}

/// The rendering code a function's `Return` value denotes, for the return table.
/// A `FuncAddr` return is a function (`PK_FUNC`); otherwise the normal trace
/// applies, and a value that is a *parameter* is resolved from the function's
/// call sites (an identity function returns whatever it was handed).
fn return_kind_code(
    functions: &[jx_ir::Function],
    shapes: &[jx_ir::lower::ShapeInfo],
    rets: &[u8],
    f: &jx_ir::Function,
    bi: usize,
    value: jx_ir::VReg,
    depth: usize,
) -> u8 {
    use jx_ir::backend::x86_64::PK_UNKNOWN;
    if depth > KIND_DEPTH {
        return PK_UNKNOWN;
    }
    // A function value returned directly.
    if returned_func_fid(f, bi, value).is_some() {
        return jx_ir::backend::x86_64::PK_FUNC;
    }
    if let Some((k, _)) = traced_print(functions, shapes, rets, f, bi, value, depth) {
        return k;
    }
    // A parameter return: join the kinds of the matching argument at every call
    // site, so `function f(p){return p;}` called with objects reads as one.
    let b = &f.blocks[bi];
    if (value.0 as usize) < b.params.len() {
        let pi = value.0 as usize;
        let fid = f.id;
        let mut joined: Option<u8> = None;
        for cf in functions.iter() {
            for (cbi, cb) in cf.blocks.as_slice().iter().enumerate() {
                for op in cb.ops.as_slice() {
                    let (callee, args) = match op {
                        jx_ir::Op::Call { callee, args }
                        | jx_ir::Op::TailCall { callee, args } => (*callee, args),
                        _ => continue,
                    };
                    let cfid = match resolve_def(cf, cbi, callee, 0).map(|(_, o)| o) {
                        Some(jx_ir::Op::FuncAddr { fid }) => *fid,
                        _ => continue,
                    };
                    if cfid != fid {
                        continue;
                    }
                    if let Some(arg) = args.get(pi) {
                        let k = return_kind_code(functions, shapes, rets, cf, cbi, *arg, depth + 1);
                        joined = Some(join_ret(joined, k));
                    }
                }
            }
        }
        if joined.is_some() {
            return joined.unwrap_or(PK_UNKNOWN);
        }
    }
    PK_UNKNOWN
}

/// Join two return rendering codes the way the return table needs: an unknown
/// (untraceable) code is compatible with anything, and an object code absorbs
/// the small-integer-like scalars, whose runtime value the alignment check in
/// `jx_print_obj` already sorts out. Two genuinely different representations
/// (an object and a float, say) join to unknown.
fn join_ret(a: Option<u8>, k: u8) -> u8 {
    use jx_ir::backend::x86_64::{PK_BOOL, PK_INT, PK_NULL, PK_OBJ, PK_UNDEF, PK_UNKNOWN};
    let small = |x: u8| matches!(x, PK_INT | PK_BOOL | PK_NULL | PK_UNDEF);
    match a {
        None => k,
        Some(p) if p == k => p,
        Some(PK_UNKNOWN) => k,
        Some(p) if k == PK_UNKNOWN => p,
        Some(PK_OBJ) if small(k) => PK_OBJ,
        Some(p) if small(p) && k == PK_OBJ => PK_OBJ,
        Some(_) => PK_UNKNOWN,
    }
}

/// The name node infers for an anonymous function expression stored in an
/// object field: the field's own name (`{f: function(){}}` names it `f`).
/// `None` for a function that is not stored in an object field — a variable
/// binding, an array element, or a function that already carries a name.
fn inferred_field_name(
    functions: &[jx_ir::Function],
    shapes: &[jx_ir::lower::ShapeInfo],
    fid: jx_ir::FId,
) -> Option<String> {
    for f in functions {
        for (bi, b) in f.blocks.as_slice().iter().enumerate() {
            for op in b.ops.as_slice() {
                let (object, offset, value) = match op {
                    jx_ir::Op::Store {
                        object,
                        offset,
                        value,
                        ..
                    } => (*object, *offset, *value),
                    _ => continue,
                };
                let stored_fid = match resolve_def(f, bi, value, 0).map(|(_, o)| o) {
                    Some(jx_ir::Op::FuncAddr { fid }) => *fid,
                    _ => continue,
                };
                if stored_fid != fid {
                    continue;
                }
                // Only an object field names its function; an array element
                // does not, and `static_shape_of` answers `None` for an array.
                let sid = match static_shape_of(functions, shapes, f, bi, object, 0) {
                    Some(s) => s,
                    None => continue,
                };
                let slot = (offset / 8).saturating_sub(1) as usize;
                let s = match shapes.iter().find(|s| s.id.0 == sid) {
                    Some(s) => s,
                    None => continue,
                };
                if let Some(name) = s.field_names.get(slot) {
                    return Some(name.clone());
                }
            }
        }
    }
    None
}

/// node names a function expression after the variable it initialises
/// (`let g = function(){}` prints `[Function: g]`; an arrow likewise), which
/// the lowering does not record — it names every expression `<anonymous>`.
/// Recover that name from the AST by replaying the lowerer's function-queue
/// order: within every scope (a function body or a block) `function`
/// declarations are hoisted first, then the statements are lowered in source
/// order, and each function's body is a fresh scope processed breadth-first.
/// The result maps the anonymous function's `FId` to its variable name.
///
/// A recorded name is only ever the *direct* initialiser of a `let`/`const`/
/// `var` declarator (the one syntactic position node infers a name from), so a
/// function passed as an argument or stored in a field stays anonymous. The
/// replay is reconciled against the SSA before use: if the anonymous-function
/// count or any recorded id disagrees with the compiled functions, the map is
/// emptied, so a function keeps its anonymous name rather than risk a wrong
/// one. `FId(1)` is `<main>`, so ids start at 2.
/// The compile-time text `e` denotes, mirroring the lowering's `static_str`
/// (a string literal, a `+` of two such texts, or a name bound to a string
/// literal in the scope being scanned — `str_names`).
fn literal_text(
    e: &jx_ir::frontend::Expr,
    str_names: &std::collections::HashMap<String, String>,
) -> Option<String> {
    use jx_ir::frontend::{BinOp, Expr, Literal};
    match e {
        Expr::Lit(Literal::Str(s) | Literal::Template(s)) => Some(s.clone()),
        Expr::Var(n) => str_names.get(n).cloned(),
        Expr::Binary { op: BinOp::Add, left, right } => {
            Some(format!("{}{}", literal_text(left, str_names)?, literal_text(right, str_names)?))
        }
        _ => None,
    }
}

/// True when any *function body* in `program` contains a direct
/// `eval("<literal>")` call whose text declares `var`/function bindings at
/// its own top level. Such an eval must bind them in the caller's variable
/// environment; the compiled path's inlined literal eval would scope them to
/// the eval itself, so the driver runs these programs on the generic path
/// instead. Top-level matches also need the semantic path when global lexical
/// declarations may conflict with the eval variable declarations.
fn fn_scoped_direct_eval_var(program: &jx_ir::frontend::Program) -> bool {
    use jx_ir::frontend::Stmt;
    let mut queue: std::collections::VecDeque<Vec<Stmt>> = std::collections::VecDeque::new();
    // Scan the top level without recording matches (global scope is fine) and
    // queue every function body for its own scan. Each function scope gets a
    // fresh map of the names bound to string literals in it, mirroring the
    // lowering's `static_str`, which folds `eval(s)` for a `var s = "…"`.
    let mut ignore = false;
    let mut top_names: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    scan_stmts_for_eval_var(&program.body, &mut top_names, &mut ignore, &mut queue);
    // A direct eval introducing var/function bindings can collide with
    // the global declarative environment. Inlining it into a new AOT
    // scope would bypass EvalDeclarationInstantiation's conflict checks.
    // Retain the existing fast path for top-level code without lexicals.
    if ignore && program.body.iter().any(|s| matches!(s,
        Stmt::VarDecl { kind, .. } if kind.is_lexical()) || matches!(s, Stmt::Class(_))) {
        return true;
    }
    while let Some(body) = queue.pop_front() {
        let mut found = false;
        let mut names: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        scan_stmts_for_eval_var(&body, &mut names, &mut found, &mut queue);
        if found {
            return true;
        }
    }
    false
}

/// Walk statements looking for direct literal `eval("…")` calls whose text
/// declares caller-scope `var`/function bindings. Function bodies are queued
/// (in `queue`) rather than scanned inline, so each is scanned as its own
/// scope; `found` records a match in the scope currently being scanned.
fn scan_stmts_for_eval_var(
    stmts: &[jx_ir::frontend::Stmt],
    str_names: &mut std::collections::HashMap<String, String>,
    found: &mut bool,
    queue: &mut std::collections::VecDeque<Vec<jx_ir::frontend::Stmt>>,
) {
    use jx_ir::frontend::{ForInit, Stmt};
    for s in stmts {
        match s {
            Stmt::Function(f) => queue.push_back(f.body.clone()),
            Stmt::Class(c) => {
                if let Some(e) = &c.superclass {
                    scan_expr_for_eval_var(e, str_names, found, queue);
                }
                for d in &c.decorators {
                    scan_expr_for_eval_var(d, str_names, found, queue);
                }
                for m in &c.members {
                    if let Some(k) = &m.computed_key {
                        scan_expr_for_eval_var(k, str_names, found, queue);
                    }
                    if let Some(i) = &m.init {
                        scan_expr_for_eval_var(i, str_names, found, queue);
                    }
                    queue.push_back(m.func.body.clone());
                }
            }
            Stmt::Block(b) => scan_stmts_for_eval_var(b, str_names, found, queue),
            Stmt::Expr(e) => scan_expr_for_eval_var(e, str_names, found, queue),
            Stmt::VarDecl { decls, .. } => {
                for d in decls {
                    if let Some(e) = &d.init {
                        if let Some(t) = literal_text(e, str_names) {
                            str_names.insert(d.name.clone(), t);
                        }
                        scan_expr_for_eval_var(e, str_names, found, queue);
                    }
                }
            }
            Stmt::Return(Some(e)) => scan_expr_for_eval_var(e, str_names, found, queue),
            Stmt::If { cond, then, else_ } => {
                scan_expr_for_eval_var(cond, str_names, found, queue);
                scan_stmts_for_eval_var(std::slice::from_ref(then), str_names, found, queue);
                if let Some(e) = else_ {
                    scan_stmts_for_eval_var(std::slice::from_ref(e), str_names, found, queue);
                }
            }
            Stmt::While { cond, body } => {
                scan_expr_for_eval_var(cond, str_names, found, queue);
                scan_stmts_for_eval_var(std::slice::from_ref(body), str_names, found, queue);
            }
            Stmt::DoWhile { body, cond } => {
                scan_stmts_for_eval_var(std::slice::from_ref(body), str_names, found, queue);
                scan_expr_for_eval_var(cond, str_names, found, queue);
            }
            Stmt::For { init, cond, update, body } => {
                match init {
                    ForInit::None => {}
                    ForInit::Expr(e) => scan_expr_for_eval_var(e, str_names, found, queue),
                    ForInit::Var { decls, .. } => {
                        for d in decls {
                            if let Some(e) = &d.init {
                                if let Some(t) = literal_text(e, str_names) {
                                    str_names.insert(d.name.clone(), t);
                                }
                                scan_expr_for_eval_var(e, str_names, found, queue);
                            }
                        }
                    }
                }
                if let Some(c) = cond {
                    scan_expr_for_eval_var(c, str_names, found, queue);
                }
                if let Some(u) = update {
                    scan_expr_for_eval_var(u, str_names, found, queue);
                }
                scan_stmts_for_eval_var(std::slice::from_ref(body), str_names, found, queue);
            }
            Stmt::ForOf { iterable, body, .. } | Stmt::ForIn { object: iterable, body, .. } => {
                scan_expr_for_eval_var(iterable, str_names, found, queue);
                scan_stmts_for_eval_var(std::slice::from_ref(body), str_names, found, queue);
            }
            Stmt::Switch { disc, cases } => {
                scan_expr_for_eval_var(disc, str_names, found, queue);
                for c in cases {
                    if let Some(t) = &c.test {
                        scan_expr_for_eval_var(t, str_names, found, queue);
                    }
                    scan_stmts_for_eval_var(&c.body, str_names, found, queue);
                }
            }
            Stmt::Try { body, catch, finally } => {
                scan_stmts_for_eval_var(std::slice::from_ref(body), str_names, found, queue);
                if let Some(c) = catch {
                    scan_stmts_for_eval_var(std::slice::from_ref(&c.body), str_names, found, queue);
                }
                if let Some(f) = finally {
                    scan_stmts_for_eval_var(std::slice::from_ref(f), str_names, found, queue);
                }
            }
            Stmt::With { obj, body } => {
                scan_expr_for_eval_var(obj, str_names, found, queue);
                scan_stmts_for_eval_var(std::slice::from_ref(body), str_names, found, queue);
            }
            Stmt::Throw(e) => scan_expr_for_eval_var(e, str_names, found, queue),
            _ => {}
        }
    }
}

/// Walk one expression for direct literal `eval("…")` calls; see
/// [`fn_scoped_direct_eval_var`].
fn scan_expr_for_eval_var(
    e: &jx_ir::frontend::Expr,
    str_names: &mut std::collections::HashMap<String, String>,
    found: &mut bool,
    queue: &mut std::collections::VecDeque<Vec<jx_ir::frontend::Stmt>>,
) {
    use jx_ir::frontend::Expr;
    match e {
        Expr::Function(fe) => match &fe.body {
            jx_ir::frontend::FunctionBody::Block(stmts) => queue.push_back(stmts.clone()),
            jx_ir::frontend::FunctionBody::Expr(b) => scan_expr_for_eval_var(b, str_names, found, queue),
        },
        Expr::Binary { left, right, .. } => {
            scan_expr_for_eval_var(left, str_names, found, queue);
            scan_expr_for_eval_var(right, str_names, found, queue);
        }
        Expr::Unary { arg, .. } | Expr::Update { arg, .. } => scan_expr_for_eval_var(arg, str_names, found, queue),
        Expr::Assign { target, value, .. } => {
            scan_expr_for_eval_var(target, str_names, found, queue);
            scan_expr_for_eval_var(value, str_names, found, queue);
        }
        Expr::Ternary { cond, then, else_ } => {
            scan_expr_for_eval_var(cond, str_names, found, queue);
            scan_expr_for_eval_var(then, str_names, found, queue);
            scan_expr_for_eval_var(else_, str_names, found, queue);
        }
        Expr::Call { callee, args } | Expr::New { callee, args } => {
            // A call spelled `eval(<one string literal>)` is a direct eval
            // when `eval` is the builtin; its text's top-level `var`/function
            // declarations belong to the caller's variable environment.
            if let (Expr::Var(name), [arg]) = (&**callee, &args[..]) {
                if name == "eval" {
                    if let Some(text) = literal_text(arg, str_names) {
                        // The front end does not apply ASI at end of input, so
                        // a trailing `;` is retried before giving up on the
                        // text (a real eval accepts both).
                        let sub = jx_ir::frontend::parse_dynamic(&text)
                            .or_else(|_| jx_ir::frontend::parse_dynamic(&format!("{};", text)));
                        if let Ok(sub) = sub {
                            if jx_ir::dynamic::t0_runtime::declares_caller_var_binding(&sub.body)
                            {
                                *found = true;
                            }
                        }
                    }
                }
            }
            scan_expr_for_eval_var(callee, str_names, found, queue);
            for a in args {
                scan_expr_for_eval_var(a, str_names, found, queue);
            }
        }
        Expr::Member { obj, prop, computed } => {
            scan_expr_for_eval_var(obj, str_names, found, queue);
            if *computed {
                scan_expr_for_eval_var(prop, str_names, found, queue);
            }
        }
        Expr::Array(elems) => {
            for a in elems {
                scan_expr_for_eval_var(a, str_names, found, queue);
            }
        }
        Expr::Object(props) => {
            for p in props {
                if p.computed {
                    scan_expr_for_eval_var(&p.key, str_names, found, queue);
                }
                if let Some(f) = &p.func {
                    if let jx_ir::frontend::FunctionBody::Block(stmts) = &f.body {
                        queue.push_back(stmts.clone());
                    }
                } else {
                    scan_expr_for_eval_var(&p.value, str_names, found, queue);
                }
            }
        }
        Expr::Lit(_) | Expr::Var(_) => {}
    }
}

fn inferred_var_names(
    program: &jx_ir::frontend::Program,
    functions: &[jx_ir::Function],
) -> std::collections::HashMap<u32, String> {
    let mut fid: u32 = 2;
    let mut names: std::collections::HashMap<u32, String> = std::collections::HashMap::new();
    let mut anon_count: u32 = 0;
    let mut queue: std::collections::VecDeque<Vec<jx_ir::frontend::Stmt>> =
        std::collections::VecDeque::new();
    queue.push_back(program.body.clone());
    while let Some(scope) = queue.pop_front() {
        walk_scope_for_funcs(&scope, &mut fid, &mut names, &mut anon_count, &mut queue);
    }
    // Reconcile with the SSA. The anonymous-function count must match exactly,
    // and every recorded id must name an anonymous function; a mismatch means
    // the replay diverged from the lowering, so no name is safe to apply.
    let is_anon = |f: &jx_ir::Function| f.name.is_empty() || f.name == "<anonymous>";
    let ssa_anon = functions.iter().filter(|f| is_anon(f)).count() as u32;
    if anon_count != ssa_anon {
        return std::collections::HashMap::new();
    }
    for &id in names.keys() {
        let ok = functions
            .get((id as usize).checked_sub(1).unwrap_or(usize::MAX))
            .map(is_anon)
            .unwrap_or(false);
        if !ok {
            return std::collections::HashMap::new();
        }
    }
    names
}

/// Hoist-then-lower one scope (a function body or a block), matching the
/// lowerer: top-level `function` declarations are queued first, then the
/// statements are walked in source order (skipping the already-hoisted
/// declarations).
fn walk_scope_for_funcs(
    stmts: &[jx_ir::frontend::Stmt],
    fid: &mut u32,
    names: &mut std::collections::HashMap<u32, String>,
    anon_count: &mut u32,
    queue: &mut std::collections::VecDeque<Vec<jx_ir::frontend::Stmt>>,
) {
    for s in stmts {
        if let jx_ir::frontend::Stmt::Function(f) = s {
            *fid += 1;
            queue.push_back(f.body.clone());
        }
    }
    for s in stmts {
        if matches!(s, jx_ir::frontend::Stmt::Function(_)) {
            continue; // counted in the hoist pass above
        }
        walk_stmt_for_funcs(s, fid, names, anon_count, queue);
    }
}

/// Walk one statement, counting every function expression/arrow in lowering
/// order and recording the variable name of a direct-initialiser anonymous
/// function. Function *bodies* are not descended into here — each is queued as
/// its own breadth-first scope.
fn walk_stmt_for_funcs(
    s: &jx_ir::frontend::Stmt,
    fid: &mut u32,
    names: &mut std::collections::HashMap<u32, String>,
    anon_count: &mut u32,
    queue: &mut std::collections::VecDeque<Vec<jx_ir::frontend::Stmt>>,
) {
    use jx_ir::frontend::{Expr, Stmt};
    match s {
        // A declaration nested in a branch (not a scope's top level) is queued
        // in place, exactly as the lowerer's `lower_stmt` does.
        Stmt::Function(f) => {
            *fid += 1;
            queue.push_back(f.body.clone());
        }
        Stmt::Block(stmts) => walk_scope_for_funcs(stmts, fid, names, anon_count, queue),
        Stmt::Expr(e) => walk_expr_for_funcs(e, None, fid, names, anon_count, queue),
        Stmt::VarDecl { decls, .. } => {
            for d in decls {
                match &d.init {
                    Some(Expr::Function(fe)) => {
                        count_func_for_names(fe, Some(d.name.clone()), fid, names, anon_count, queue)
                    }
                    Some(e) => walk_expr_for_funcs(e, None, fid, names, anon_count, queue),
                    None => {}
                }
            }
        }
        Stmt::Return(Some(e)) => walk_expr_for_funcs(e, None, fid, names, anon_count, queue),
        Stmt::If { cond, then, else_ } => {
            walk_expr_for_funcs(cond, None, fid, names, anon_count, queue);
            walk_stmt_for_funcs(then, fid, names, anon_count, queue);
            if let Some(e) = else_ {
                walk_stmt_for_funcs(e, fid, names, anon_count, queue);
            }
        }
        Stmt::While { cond, body } => {
            walk_expr_for_funcs(cond, None, fid, names, anon_count, queue);
            walk_stmt_for_funcs(body, fid, names, anon_count, queue);
        }
        Stmt::DoWhile { body, cond } => {
            walk_stmt_for_funcs(body, fid, names, anon_count, queue);
            walk_expr_for_funcs(cond, None, fid, names, anon_count, queue);
        }
        Stmt::For { init, cond, update, body } => {
            walk_for_init_for_funcs(init, fid, names, anon_count, queue);
            if let Some(c) = cond {
                walk_expr_for_funcs(c, None, fid, names, anon_count, queue);
            }
            if let Some(u) = update {
                walk_expr_for_funcs(u, None, fid, names, anon_count, queue);
            }
            walk_stmt_for_funcs(body, fid, names, anon_count, queue);
        }
        Stmt::ForOf { iterable, body, .. } => {
            walk_expr_for_funcs(iterable, None, fid, names, anon_count, queue);
            walk_stmt_for_funcs(body, fid, names, anon_count, queue);
        }
        Stmt::ForIn { object, body, .. } => {
            walk_expr_for_funcs(object, None, fid, names, anon_count, queue);
            walk_stmt_for_funcs(body, fid, names, anon_count, queue);
        }
        Stmt::Switch { disc, cases } => {
            walk_expr_for_funcs(disc, None, fid, names, anon_count, queue);
            for c in cases {
                if let Some(t) = &c.test {
                    walk_expr_for_funcs(t, None, fid, names, anon_count, queue);
                }
                for st in &c.body {
                    walk_stmt_for_funcs(st, fid, names, anon_count, queue);
                }
            }
        }
        _ => {} // Break, Continue, Empty, Class, With, Return(None)
    }
}

/// Walk a C-style `for` init clause.
fn walk_for_init_for_funcs(
    init: &jx_ir::frontend::ForInit,
    fid: &mut u32,
    names: &mut std::collections::HashMap<u32, String>,
    anon_count: &mut u32,
    queue: &mut std::collections::VecDeque<Vec<jx_ir::frontend::Stmt>>,
) {
    use jx_ir::frontend::{Expr, ForInit};
    match init {
        ForInit::None => {}
        ForInit::Expr(e) => walk_expr_for_funcs(e, None, fid, names, anon_count, queue),
        ForInit::Var { decls, .. } => {
            for d in decls {
                match &d.init {
                    Some(Expr::Function(fe)) => {
                        count_func_for_names(fe, None, fid, names, anon_count, queue)
                    }
                    Some(e) => walk_expr_for_funcs(e, None, fid, names, anon_count, queue),
                    None => {}
                }
            }
        }
    }
}

/// Walk one expression, counting every function expression/arrow it contains
/// (but not descending into a function's own body — that is a separate scope).
/// `var_name` is `Some` only for a function that is a declarator's direct
/// initialiser, the one position node infers a name from.
fn walk_expr_for_funcs(
    e: &jx_ir::frontend::Expr,
    var_name: Option<String>,
    fid: &mut u32,
    names: &mut std::collections::HashMap<u32, String>,
    anon_count: &mut u32,
    queue: &mut std::collections::VecDeque<Vec<jx_ir::frontend::Stmt>>,
) {
    use jx_ir::frontend::Expr;
    let none = || None;
    match e {
        Expr::Function(fe) => count_func_for_names(fe, var_name, fid, names, anon_count, queue),
        Expr::Binary { left, right, .. } => {
            walk_expr_for_funcs(left, none(), fid, names, anon_count, queue);
            walk_expr_for_funcs(right, none(), fid, names, anon_count, queue);
        }
        Expr::Unary { arg, .. } | Expr::Update { arg, .. } => {
            walk_expr_for_funcs(arg, none(), fid, names, anon_count, queue);
        }
        Expr::Assign { target, value, .. } => {
            walk_expr_for_funcs(target, none(), fid, names, anon_count, queue);
            walk_expr_for_funcs(value, none(), fid, names, anon_count, queue);
        }
        Expr::Ternary { cond, then, else_ } => {
            walk_expr_for_funcs(cond, none(), fid, names, anon_count, queue);
            walk_expr_for_funcs(then, none(), fid, names, anon_count, queue);
            walk_expr_for_funcs(else_, none(), fid, names, anon_count, queue);
        }
        Expr::Call { callee, args } | Expr::New { callee, args } => {
            walk_expr_for_funcs(callee, none(), fid, names, anon_count, queue);
            for a in args {
                walk_expr_for_funcs(a, none(), fid, names, anon_count, queue);
            }
        }
        Expr::Member { obj, prop, computed } => {
            walk_expr_for_funcs(obj, none(), fid, names, anon_count, queue);
            if *computed {
                walk_expr_for_funcs(prop, none(), fid, names, anon_count, queue);
            }
        }
        Expr::Array(elems) => {
            for a in elems {
                walk_expr_for_funcs(a, none(), fid, names, anon_count, queue);
            }
        }
        Expr::Object(props) => {
            for p in props {
                if p.computed {
                    walk_expr_for_funcs(&p.key, none(), fid, names, anon_count, queue);
                }
                // A function-valued property is lowered as a *method* named
                // after the property (or the function's own name), so it is
                // never anonymous — count its id and queue its body, but record
                // no variable name and do not tally it as anonymous.
                if let Expr::Function(fe) = &p.value {
                    *fid += 1;
                    if let jx_ir::frontend::FunctionBody::Block(stmts) = &fe.body {
                        queue.push_back(stmts.clone());
                    }
                } else {
                    walk_expr_for_funcs(&p.value, none(), fid, names, anon_count, queue);
                }
            }
        }
        Expr::Lit(_) | Expr::Var(_) => {}
    }
}

/// Account for one function expression/arrow: assign it the next `FId`, record
/// its variable name when it is anonymous and bound directly to one, count it
/// as anonymous when it carries no name, and queue its body as a breadth-first
/// scope.
fn count_func_for_names(
    fe: &jx_ir::frontend::FunctionExpr,
    var_name: Option<String>,
    fid: &mut u32,
    names: &mut std::collections::HashMap<u32, String>,
    anon_count: &mut u32,
    queue: &mut std::collections::VecDeque<Vec<jx_ir::frontend::Stmt>>,
) {
    let this_fid = *fid;
    *fid += 1;
    if fe.name.is_none() {
        *anon_count += 1;
        if let Some(name) = var_name {
            names.insert(this_fid, name);
        }
    }
    match &fe.body {
        jx_ir::frontend::FunctionBody::Block(stmts) => queue.push_back(stmts.clone()),
        jx_ir::frontend::FunctionBody::Expr(_) => {}
    }
}

/// The rendering code the print argument `value` denotes, traced through the
/// ops that produced it, plus — when the defining op is a `Load`/`LoadElem` the
/// lowering typed `JxValue` — the precise type to retype it with, so the
/// backend can see what the shape table already records.
///
/// A non-float field load and every `PackedObject` element load are typed
/// `JxValue` because one slot has to serve every representation; the shape
/// table (for a field) or the literal's element stores (for an element) still
/// carry the real type.
fn traced_print(
    functions: &[jx_ir::Function],
    shapes: &[jx_ir::lower::ShapeInfo],
    rets: &[u8],
    func: &jx_ir::Function,
    bi: usize,
    value: jx_ir::VReg,
    depth: usize,
) -> Option<(u8, Option<jx_ir::Type>)> {
    use jx_ir::backend::x86_64::{print_kind_of, PK_OBJ, PK_UNKNOWN};
    if depth > KIND_DEPTH {
        return None;
    }
    if let Some(t) = vreg_type(func, bi, value) {
        let k = print_kind_of(&t);
        if k != PK_UNKNOWN {
            return Some((k, None));
        }
    }
    let (dbi, def) = resolve_def(func, bi, value, 0)?;
    match def {
        jx_ir::Op::Load { object, offset, .. } => {
            let sid = static_shape_of(functions, shapes, func, dbi, *object, depth)?;
            let slot = (offset / 8).saturating_sub(1) as usize;
            let s = shapes.iter().find(|s| s.id.0 == sid)?;
            // A field holding an object records the inner shape, which
            // `field_tys` cannot: the outer literal is typed before the inner
            // one is lowered, so `type_of` sees no shape with those names yet.
            if let Some(inner) = s.field_shapes.get(slot).cloned().flatten() {
                return Some((PK_OBJ, Some(jx_ir::Type::ShapeObject(inner.0))));
            }
            let t = s.field_tys.get(slot).cloned().flatten()?;
            let k = print_kind_of(&t);
            if k == PK_UNKNOWN {
                None
            } else {
                Some((k, Some(t)))
            }
        }
        jx_ir::Op::LoadElem { object, .. } => {
            let t = elem_ty_of_stores(func, dbi, *object)?;
            let k = print_kind_of(&t);
            if k == PK_UNKNOWN {
                None
            } else {
                Some((k, Some(t)))
            }
        }
        jx_ir::Op::Call { callee, .. } | jx_ir::Op::TailCall { callee, .. } => {
            let fid = match resolve_def(func, dbi, *callee, 0) {
                Some((_, jx_ir::Op::FuncAddr { fid })) => fid.0 as usize,
                _ => return None,
            };
            let k = *rets.get(fid.saturating_sub(1))?;
            if k == PK_UNKNOWN {
                None
            } else {
                Some((k, None))
            }
        }
        jx_ir::Op::AllocObject { .. } | jx_ir::Op::AllocArray { .. } => Some((PK_OBJ, None)),
        _ => None,
    }
}

/// The type every element store into the array `object` denotes holds, when
/// they all agree on one object or array type. The element-kind word cannot
/// say — a string, a bool, `null`, an object and an integer all share
/// `PackedObject` — and a `LoadElem`'s own type is `JxValue` for one.
fn elem_ty_of_stores(
    func: &jx_ir::Function,
    bi: usize,
    object: jx_ir::VReg,
) -> Option<jx_ir::Type> {
    let target = resolve_def(func, bi, object, 0)?;
    let mut joined: Option<jx_ir::Type> = None;
    for (bj, block) in func.blocks.as_slice().iter().enumerate() {
        for op in block.ops.as_slice() {
            let (o, offset, value) = match op {
                jx_ir::Op::Store {
                    object: o,
                    offset,
                    value,
                    ..
                } => (*o, *offset, *value),
                _ => continue,
            };
            if offset < 8 {
                continue;
            }
            let d = match resolve_def(func, bj, o, 0) {
                Some(d) => d,
                None => continue,
            };
            if d.0 != target.0 || !std::ptr::eq(d.1, target.1) {
                continue;
            }
            let t = vreg_type(func, bj, value)?;
            joined = Some(match joined {
                None => t,
                Some(p) => p.join(&t),
            });
        }
    }
    match joined {
        Some(jx_ir::Type::ShapeObject(_)) | Some(jx_ir::Type::ArrayObject(_)) => joined,
        _ => None,
    }
}

/// Retype the `Load`/`LoadElem` that defines an object- or array-typed `print`
/// argument, so the backend's static-type test recognises it. Only a
/// `JxValue`-typed load is touched, and only with a type the shape table or the
/// literal's element stores actually prove.
fn retype_object_prints(
    functions: &mut [jx_ir::Function],
    shapes: &[jx_ir::lower::ShapeInfo],
    rets: &[u8],
) {
    for i in 0..functions.len() {
        let mut edits: Vec<(usize, usize, jx_ir::Type)> = Vec::new();
        for (bi, block) in functions[i].blocks.as_slice().iter().enumerate() {
            for (oi, op) in block.ops.as_slice().iter().enumerate() {
                if let jx_ir::Op::Print { value } = op {
                    if let Some((jx_ir::backend::x86_64::PK_OBJ, Some(t))) =
                        traced_print(functions, shapes, rets, &functions[i], bi, *value, 0)
                    {
                        edits.push((bi, oi, t));
                    }
                }
            }
        }
        for (bi, oi, t) in edits {
            let v = {
                let b = &functions[i].blocks[bi];
                match b.ops.as_slice().get(oi) {
                    Some(jx_ir::Op::Print { value }) => Some(*value),
                    _ => None,
                }
            };
            let v = match v {
                Some(v) => v,
                None => continue,
            };
            // The defining op is not necessarily in this block: a bounds check
            // or a merge hands the value over as a block parameter, and the
            // `Load`/`LoadElem` that produced it lives wherever that came from.
            let (dbi, doi) = match resolve_def_at(&functions[i], bi, v, 0) {
                Some(x) => x,
                None => continue,
            };
            if let Some(op) = functions[i].blocks[dbi].ops.as_mut_slice().get_mut(doi) {
                match op {
                    jx_ir::Op::Load { ty, .. } | jx_ir::Op::LoadElem { ty, .. } => {
                        if *ty == jx_ir::Type::JxValue {
                            *ty = t;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// eshost error-recognition tests
//
// The official test262-harness eshost agent classifies a run's error by
// applying `/\b(SyntaxError|TypeError|ReferenceError|RangeError|EvalError|
// URIError|AggregateError):\s*([^\r\n|]*)/` to combined stdout+stderr. The
// VM's runtime errors must therefore carry a literal `Name: message` (the
// old `... — TypeError` em-dash form was invisible to that regex and made
// correct errors count as failures). These tests pin the format: real op
// errors must match, and the final `jx: {}` chain printed on stderr must
// match anywhere in the line (the regex is unanchored and `[^\r\n|]*`
// stops at `|` but the match still succeeds).
// ---------------------------------------------------------------------------
#[cfg(test)]
mod eshost_error_tests {
    use jx_ir::reference::interpreter::Value;
    use jx_ir::vm::interpreter::Interpreter;

    const NAMES: [&str; 7] = [
        "SyntaxError",
        "TypeError",
        "ReferenceError",
        "RangeError",
        "EvalError",
        "URIError",
        "AggregateError",
    ];

    /// Faithful hand-roll of eshost's regex
    /// `/\b(NAME):\s*([^\r\n|]*)/`: first (name, message) match in `output`,
    /// where the name must sit on a word boundary and the message runs to
    /// the next CR/LF/`|`.
    fn eshost_match(output: &str) -> Option<(&'static str, String)> {
        for (i, _) in output.char_indices() {
            for name in NAMES {
                if !output[i..].starts_with(name) {
                    continue;
                }
                // `\b` before the name: the preceding char must be a non-word char.
                if let Some(p) = output[..i].chars().next_back() {
                    if p.is_alphanumeric() || p == '_' {
                        continue;
                    }
                }
                let Some(rest) = output[i + name.len()..].strip_prefix(':') else {
                    continue;
                };
                // `\s*` then `([^\r\n|]*)`
                let msg: String = rest
                    .trim_start_matches([' ', '\t'])
                    .chars()
                    .take_while(|c| *c != '\r' && *c != '\n' && *c != '|')
                    .collect();
                return Some((name, msg));
            }
        }
        None
    }

    #[test]
    fn vm_op_errors_match_eshost_regex() {
        let mut vm = Interpreter::new();
        let e = vm
            .vm_str_len_op(Value::Null)
            .expect_err("str_len of null must be an Err");
        assert_eq!(eshost_match(&e).map(|(n, _)| n), Some("TypeError"));

        let e = vm
            .vm_get_prop(Value::Null, Value::String("x".into()))
            .expect_err("get_prop of null must be an Err");
        let (name, msg) = eshost_match(&e).expect("get_prop error must match");
        assert_eq!(name, "TypeError");
        assert!(msg.contains("cannot read property of null/undefined"), "got: {msg}");
    }

    #[test]
    fn final_jx_error_chain_matches_eshost_regex() {
        // Exactly what `run` builds when every tier declines, and what
        // `eprintln!("jx: {}", e)` writes to stderr: `native_declined`'s
        // `format!("native: {why} | {e}")` over `vm_selected`'s
        // `format!("vm: {e}")`. The error name sits in the *last* segment,
        // so `[^\r\n|]*` runs to the end of the line and captures no
        // trailing separator space.
        let chain = format!(
            "native: {} | {}",
            "fallback: <main>'s completion value has no native rendering and the program prints nothing",
            "vm: TypeError: x is not a function"
        );
        let line = format!("jx: {chain}");
        let (name, msg) = eshost_match(&line).expect("chain must match the eshost regex");
        assert_eq!(name, "TypeError");
        assert_eq!(msg, "x is not a function"); // `[^\r\n|]*` stops at the `|`
    }

    #[test]
    fn old_em_dash_form_does_not_match() {
        // Regression guard: the pre-fix `... — TypeError` form was invisible
        // to eshost and must never come back.
        assert!(eshost_match("jx: vm: get_elem of Null — TypeError").is_none());
        assert!(eshost_match("jx: vm: call of non-function: Undefined").is_none());
    }

    #[test]
    fn parse_error_keeps_line_col_form() {
        // eshost maps the `L:C:` form to SyntaxError on its side; the name
        // regex itself must not fire on it.
        assert!(eshost_match("jx: 3:5: unexpected token").is_none());
    }

    #[test]
    fn word_boundary_is_respected() {
        // `MyTypeError:` must not match as `TypeError`.
        assert!(eshost_match("jx: MyTypeError: nope").is_none());
        assert_eq!(eshost_match("jx: vm TypeError: y").map(|(n, _)| n), Some("TypeError"));
    }
}

#[cfg(test)]
mod backend_flag_tests {
    use jx_ir::backend::metal_dispatch::{
        backend_by_name, backend_from_flag, backend_label, NativeBackend,
    };

    /// Every backend this build can name, so a test never spells a variant
    /// that does not exist in it.
    #[cfg(feature = "cranelift-backend")]
    const ALL_BACKENDS: [NativeBackend; 2] = [NativeBackend::Llvm, NativeBackend::Cranelift];
    #[cfg(not(feature = "cranelift-backend"))]
    const ALL_BACKENDS: [NativeBackend; 1] = [NativeBackend::Llvm];

    #[test]
    fn the_equals_form_is_split_from_every_other_spelling() {
        assert_eq!(super::backend_flag_value("--backend=llvm"), Some("llvm"));
        assert_eq!(super::backend_flag_value("--backend=cranelift"), Some("cranelift"));
        // An empty value is still the `=` form: the resolver reports it as an
        // unknown value rather than the parser swallowing it.
        assert_eq!(super::backend_flag_value("--backend="), Some(""));
        // The bare form has its own match arm, and a longer option must not
        // prefix-match into `--backend`.
        assert_eq!(super::backend_flag_value("--backend"), None);
        assert_eq!(super::backend_flag_value("--backendx=llvm"), None);
        assert_eq!(super::backend_flag_value("--tier=metal-only"), None);
    }

    /// The parser's resolution *is* `backend_from_flag`, so the accepted
    /// spellings, the trimming and the rejection reasons are the dispatcher
    /// contract's — asserted here so the CLI cannot drift from it.
    #[test]
    fn an_accepted_value_resolves_and_a_typo_is_a_named_error() {
        assert_eq!(backend_from_flag("llvm"), Ok(NativeBackend::Llvm));
        // Surrounding whitespace is not part of a name.
        assert_eq!(backend_from_flag("  llvm\t"), Ok(NativeBackend::Llvm));

        #[cfg(feature = "cranelift-backend")]
        assert_eq!(backend_from_flag("cranelift"), Ok(NativeBackend::Cranelift));
        #[cfg(not(feature = "cranelift-backend"))]
        {
            let err = backend_from_flag("cranelift").expect_err("not built is an error");
            assert!(
                err.contains("not compiled in"),
                "a real backend this build lacks must say so, not complain about a typo: {err}"
            );
        }

        for bad in ["", "  ", "llvm21-metal", "LLVM", "Cranelift", "x86_64", "gcc"] {
            let err = match backend_from_flag(bad) {
                Ok(b) => panic!("{bad:?} must not resolve to a backend, got {b:?}"),
                Err(e) => e,
            };
            assert!(err.contains("unknown --backend value"), "got: {err}");
            assert!(
                err.contains("\"llvm\"") && err.contains("\"cranelift\""),
                "the reason must list the accepted values: {err}"
            );
        }
    }

    /// The value published to `JX_BACKEND` is a name the resolvers accept, so
    /// a flag can never select a backend the constructors then fail to read.
    #[test]
    fn the_published_name_round_trips_through_the_resolver() {
        for value in ["llvm", "cranelift"] {
            if let Ok(b) = backend_from_flag(value) {
                assert_eq!(backend_by_name(b.name()), Some(b), "{value} must round-trip");
            }
        }
    }

    /// The trace line names the *realized* backend: LLVM keeps its historical
    /// label, Cranelift says `cranelift` — never a fixed `llvm21-metal` while
    /// another generator built the code.
    #[test]
    fn the_trace_label_names_the_realized_backend() {
        assert_eq!(backend_label(NativeBackend::Llvm), "llvm21-metal");
        #[cfg(feature = "cranelift-backend")]
        assert_eq!(backend_label(NativeBackend::Cranelift), "cranelift");
    }

    #[test]
    fn the_usage_text_documents_the_flag() {
        assert!(
            super::usage_line().contains("--backend=llvm|cranelift"),
            "got: {}",
            super::usage_line()
        );
    }

    /// A standalone emission path refuses a backend it cannot emit rather
    /// than shipping the other generator's bytes under this flag.
    #[test]
    fn a_standalone_path_refuses_a_backend_it_cannot_emit() {
        assert_eq!(super::standalone_backend_refusal(None, true), None);
        assert_eq!(super::standalone_backend_refusal(None, false), None);
        // The Metal artifact emitter is LLVM's, so LLVM is the one value it
        // accepts.
        assert_eq!(
            super::standalone_backend_refusal(Some(NativeBackend::Llvm), true),
            None
        );
        #[cfg(feature = "cranelift-backend")]
        {
            let reason = super::standalone_backend_refusal(Some(NativeBackend::Cranelift), true)
                .expect("cranelift cannot be emitted as an artifact");
            assert!(reason.contains("--backend=llvm only"), "got: {reason}");
        }
        // The legacy emitter is neither Metal backend.
        for b in ALL_BACKENDS {
            let reason = super::standalone_backend_refusal(Some(b), false)
                .expect("the legacy emitter is not a Metal backend");
            assert!(reason.contains("legacy x86_64"), "got: {reason}");
            assert!(
                reason.contains(b.name()),
                "the reason must name the requested backend: {reason}"
            );
        }
    }
}
