//! Standalone AOT artifact emission for the JX-Metal path.
//!
//! `jx --tier=metal-only -o <out> file.js` (alias `--emit-artifact <out>`)
//! compiles the program through the *same* LLVM Metal pipeline the in-memory
//! path uses and stops at a deployable artifact:
//!
//! * `<out>`      — a standalone native executable. No LLVM is linked into
//!   it and none is needed to run it: the only compiler in the loop ran on
//!   the build machine, and the image resolves against libc alone.
//! * `<out>.o`    — the relocatable LLVM object the executable was linked
//!   from (kept so the artifact can be re-linked or inspected).
//! * `<out>.jxma` — the C3 manifest: format version, target/ABI identity,
//!   blake3 hashes of both files, the entry symbol, the (empty) extern
//!   symbol list, the GC stack maps and the frame/unwind facts, optionally
//!   signed. A loader validates this before installing anything.
//!
//! The GC stack maps ship twice, in the two forms a consumer needs (BASELINE
//! F2 / contract C4): as the `.jxgcstackmaps` section of the relocatable
//! object — image-side data with hashes, read straight off the bytes — and as
//! a self-locating trailer on the manifest container, so a loader that finds
//! one can validate it against the other. Both are built from the artifact's
//! own maps and verified fail-closed before anything is written.
//!
//! The C3/P9 summaries section (JXSM) rides beside the manifest in the same
//! way: one canonical summary record for the entry plus the whole-program
//! `world_hash`, appended in section form after the signed base and inside
//! the GC trailer — the order the uniform trailer walk expects, and the same
//! section the Cranelift emitter attaches, so an LLVM artifact and a
//! Cranelift one are admitted by the same rules rather than by a
//! backend-specific one.
//!
//! Soundness rules this module enforces, in order:
//!
//! 1. **Admission is the bridge's verdict.** A program the Metal scalar
//!    bridge declines is declined here with the same error, so an artifact
//!    can never answer a question the compiled tier would have refused.
//! 2. **No unresolved runtime helpers.** An object that still imports a
//!    symbol is refused at emit time. A standalone image has no host
//!    process to patch a baked-in address into, so shipping it would be a
//!    jump to nothing — the honest outcome is a clear error, not a crash.
//!    The image is made self-contained for the whole `jx_rt_*` family rather
//!    than for the subset the current gate admits: the members with no
//!    implementation of their own are linked in as weak decliners
//!    (`backend::elf::RUNTIME_SUPPORT_SHIM_SOURCE`), so a reference to one
//!    resolves to a refusal that traps instead of to an address nothing
//!    defines. A decliner never turns a refusal into an answer.
//! 3. **The deployed shim renders exactly what the driver renders.** The
//!    generated `main` formats the completion value with the same
//!    ECMAScript `Number::toString` rules the in-memory path uses
//!    (`backend::x86_64::format_f64_v8`), so `NaN`, `-0`, `Infinity` and
//!    the shortest round-tripping digits all match byte for byte.
//! 4. **Nothing is written before the compile succeeds.** A refused
//!    emission leaves no half-written artifact behind.
//! 5. **The GC stack map section is verified, not assumed.** The section is
//!    validated against the poll sites the artifact declares, read back off
//!    the finished object, and validated again — a collector that stopped
//!    at a PC with no map would trace a garbage root.
//! 6. **The artifact admits its own summaries section.** The JXSM section is
//!    built from the object that was just finished, then run through the
//!    same fail-closed admission a loader applies, before a single byte is
//!    written. A section this build would refuse is a refused emission, not
//!    a section that ships and is discovered later.
//!
//! One further step exists and is off by default: with `JX_ARTIFACT_CACHE`
//! naming a directory and `JX_SELECTION_PROFILE` naming a corpus profile, the
//! package is also published into an artifact cache, narrowed by that profile
//! (BASELINE M4: "only native variants justified by corpus"). Neither variable
//! set means no cache I/O happens at all, so the default emission is
//! byte-for-byte what it has always been. The publish runs last and is best
//! effort: every artifact file is already on disk when it starts, and a cache
//! that cannot be written is a named diagnostic rather than a failed emission.

use std::path::{Path, PathBuf};
use std::process::Command;

use jx_ir::artifact::cache::{ArtifactCache, CacheError};
use jx_ir::artifact::format::summaries::{self, ArtifactSummaries};
use jx_ir::artifact::format::{
    ArtifactEntryRet, ArtifactUnwindInfo, ContKind, MetalArtifactManifest, NativeVariant, Package,
    StackMap, TargetFeatures, UnwindInfo,
};
use jx_ir::artifact::selection::{BACKEND_TAG_PREFIX, SELECTION_PROFILE_ENV};
use jx_ir::backend::llvm::gc::{
    GcPollSites, GcStackMapSection, append_gc_stack_map_trailer, encode_gc_stack_map_section,
    gc_stack_map_section_from_artifact, verify_gc_stack_map_section, GC_STACK_MAP_SECTION_NAME,
};
use jx_ir::backend::metal_dispatch::NativeScalar;
use jx_ir::ir::facts::grammar::FuncId as SummaryFuncId;
use jx_ir::ir::pcssa::effects::{EffectSummary, LocationSet};
use jx_ir::ir::summary::canonical::{SummaryExtras, SummaryRecord};
use jx_ir::ir::summary::serialize::FunctionSummary;
use jx_ir::ir::summary::world_match::{LoadingWorld, WorldDeps};
use jx_ir::ir::types::Type;

/// What one successful emission produced. Every size is in bytes.
#[derive(Debug, Clone)]
pub struct ArtifactReport {
    /// Path of the standalone executable (empty when only an object was
    /// emitted).
    pub artifact_path: String,
    /// Path of the relocatable object.
    pub object_path: String,
    /// Path of the C3 manifest container.
    pub manifest_path: String,
    pub entry_symbol: String,
    /// `"i64"` or `"f64"` — the completion representation.
    pub entry_ret: String,
    pub object_bytes: usize,
    pub image_bytes: usize,
    pub manifest_bytes: usize,
    /// Symbols the object left undefined. Always empty on success.
    pub extern_symbols: Vec<String>,
    /// Number of GC stack-map records embedded in the manifest.
    pub stack_maps: usize,
    /// Size in bytes of the encoded JXGM `.jxgcstackmaps` section carried by
    /// the object (and repeated as the manifest's trailer).
    pub gc_section_bytes: usize,
    /// Whether a standalone executable was linked (false for `-o x.o`).
    pub linked: bool,
}

/// The deployment shim: a process entry point plus the host-side rendering
/// of the completion value.
///
/// It is generated rather than checked in because the entry symbol and the
/// completion representation are properties of the compiled unit. Everything
/// it does besides calling the entry and printing is the ECMAScript
/// `Number::toString` algorithm, transcribed from
/// `backend::x86_64::format_f64_v8` so the two renderers cannot drift:
/// shortest round-tripping digits, `k`/`n` decomposition, `NaN`,
/// `Infinity`/`-Infinity`, and the signed zero.
fn shim_source(entry_symbol: &str, ret: NativeScalar) -> String {
    let decl = match ret {
        NativeScalar::I64 => format!("extern long long {entry_symbol}(void);"),
        NativeScalar::F64 => format!("extern double {entry_symbol}(void);"),
    };
    let call = match ret {
        NativeScalar::I64 => format!("long long v = {entry_symbol}();\n    printf(\"%lld\\n\", v);"),
        NativeScalar::F64 => {
            format!("double v = {entry_symbol}();\n    fputs(jx_format_f64(v), stdout);\n    putchar('\\n');")
        }
    };
    format!(
        r#"/* Generated by `jx --tier=metal-only -o`. Do not edit.
 *
 * Deployment shim for a standalone JX-Metal AOT artifact. The guest code is
 * already inside the linked object; this file supplies only the process
 * entry point and the host-side rendering of <main>'s completion value,
 * exactly as the in-memory driver renders it.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

{decl}

/* ECMAScript Number::toString, transcribed from
 * backend::x86_64::format_f64_v8 so the deployed renderer and the driver's
 * cannot drift: NaN, Infinity/-Infinity, signed zero, shortest
 * round-tripping digits, then the spec's k/n decomposition, then the sign.
 *
 * The sign is written *last*, into the slot reserved in front of the body,
 * exactly as the Rust version prepends `-` to the finished body. */
static const char *jx_format_f64(double v) {{
    static char out[64];
    if (isnan(v)) return "NaN";
    if (isinf(v)) return v < 0.0 ? "-Infinity" : "Infinity";
    if (v == 0.0) return signbit(v) ? "-0" : "0";

    const int neg = signbit(v);
    const double a = fabs(v);

    /* Shortest round-tripping digits: the fewest significant decimal digits
     * that read back as `a`. This is what Rust's `{{:e}}` produces. */
    char sci[64];
    int p;
    for (p = 1; p <= 17; p++) {{
        snprintf(sci, sizeof sci, "%.*e", p - 1, a);
        if (strtod(sci, NULL) == a) break;
    }}
    char *ep = strchr(sci, 'e');
    if (ep == NULL) {{
        /* No exponent at all (cannot happen with %e, but stay total). */
        snprintf(out, sizeof out, "%s%s", neg ? "-" : "", sci);
        return out;
    }}
    *ep = '\0';
    const int exp10 = atoi(ep + 1);

    char digits[40];
    int k = 0;
    for (const char *q = sci; *q != '\0' && k < (int)sizeof digits - 1; q++) {{
        if (*q != '.') digits[k++] = *q;
    }}
    digits[k] = '\0';
    const int n = exp10 + 1;

    /* The body is written after the sign slot; `cap` is what is left. Every
     * append is clamped, so a future edit that forgets a bound truncates
     * instead of corrupting the stack. */
    char *b = out + neg;
    const int cap = (int)sizeof out - neg - 1;
    int len = 0;
    if (k <= n && n <= 21) {{
        /* Integer: pad with trailing zeros (100 from 1e2). */
        for (int i = 0; i < k && len < cap; i++) b[len++] = digits[i];
        for (int i = k; i < n && len < cap; i++) b[len++] = '0';
    }} else if (0 < n && n <= 21) {{
        /* The point sits inside the digit string (1.5 from 1.5e0). */
        for (int i = 0; i < n && len < cap; i++) b[len++] = digits[i];
        if (len < cap) b[len++] = '.';
        for (int i = n; i < k && len < cap; i++) b[len++] = digits[i];
    }} else if (-6 < n && n <= 0) {{
        /* Small magnitude: leading zeros after the point (0.001). */
        if (len < cap) b[len++] = '0';
        if (len < cap) b[len++] = '.';
        for (int i = 0; i < -n && len < cap; i++) b[len++] = '0';
        for (int i = 0; i < k && len < cap; i++) b[len++] = digits[i];
    }} else {{
        /* Exponent form; the printed exponent always carries a sign, so
         * 1e21 reads 1e+21. A single digit has no point (1e+21, not 1.e+21). */
        if (len < cap) b[len++] = digits[0];
        if (k > 1) {{
            if (len < cap) b[len++] = '.';
            for (int i = 1; i < k && len < cap; i++) b[len++] = digits[i];
        }}
        if (len < cap) b[len++] = 'e';
        const int e = n - 1;
        if (len < cap) b[len++] = e >= 0 ? '+' : '-';
        int ae = e >= 0 ? e : -e;
        char eb[16];
        int el = 0;
        if (ae == 0) eb[el++] = '0';
        while (ae > 0 && el < (int)sizeof eb - 1) {{
            eb[el++] = (char)('0' + ae % 10);
            ae /= 10;
        }}
        while (el > 0 && len < cap) b[len++] = eb[--el];
    }}
    if (neg) out[0] = '-';
    b[len] = '\0';
    return out;
}}

int main(void) {{
    {call}
    return 0;
}}
"#,
        decl = decl,
        call = call,
    )
}

/// Candidate C compilers, in preference order. `$CC` wins so a build system
/// can pin one; the rest are the usual names on a Unix host.
fn linker_candidates() -> Vec<String> {
    let mut v: Vec<String> = Vec::new();
    if let Ok(cc) = std::env::var("CC") {
        if !cc.trim().is_empty() {
            v.push(cc.trim().to_string());
        }
    }
    for c in ["cc", "gcc", "clang"] {
        if !v.iter().any(|x| x == c) {
            v.push(c.to_string());
        }
    }
    v
}

/// Root for the link scratch directories. Kept under the approved
/// per-task scratch root so nothing leaks into the system temp dir.
fn scratch_root() -> PathBuf {
    let root = Path::new("/tmp/opencode/metal-artifact");
    if std::fs::create_dir_all(root).is_ok() {
        return root.to_path_buf();
    }
    std::env::temp_dir().join("jx-metal-artifact")
}

/// Fixed file names for the deployment shim's source and for the staged
/// guest object.
///
/// The *names* are part of the artifact's bytes: `cc` records the
/// translation unit's name as an `STT_FILE` symbol, and the linker carries
/// that symbol into the linked image's `.strtab` verbatim (and the
/// `.note.gnu.build-id` hashes the result). A name built from a pid or a
/// clock reading therefore makes the deployed image depend on *which
/// process* linked it — the same program, linked twice, hashes differently,
/// and an AOT artifact cache keyed on content would miss every time.
/// Uniqueness comes from the per-call scratch **directory** instead, which
/// never reaches the symbol table.
const SHIM_SOURCE_NAME: &str = "jx_shim.c";
const GUEST_OBJECT_NAME: &str = "jx_guest.o";
/// Fixed name of the staged runtime-helper support object. Same rule as the
/// two above: the name reaches the image's symbol table, so it is fixed and
/// uniqueness comes from the scratch directory.
const RUNTIME_SUPPORT_OBJECT_NAME: &str = "jx_rt_support.o";

/// A fresh scratch directory for one link.
///
/// Unique per process and call (the machine is shared and a test binary
/// emits on parallel threads), but every file inside it has a fixed name —
/// see [`SHIM_SOURCE_NAME`].
fn link_scratch_dir() -> PathBuf {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    scratch_root().join(format!(
        "jx_link_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ))
}

/// Emit a standalone AOT artifact for `source` at `out_path`.
///
/// On success every file named in the returned report exists and the
/// manifest's hashes match the bytes on disk. On failure nothing is written
/// (a partially emitted artifact is worse than none) and the error says
/// which gate refused.
pub fn emit(source: &str, out_path: &str) -> Result<ArtifactReport, String> {
    use jx_ir::frontend;
    use jx_ir::lower::AstLowerer;
    use jx_ir::region::Region;

    // 1. Parse + lower exactly as the in-memory Metal path does.
    let program = frontend::parse(source)?;
    let mut region = Region::new();
    let lowered = AstLowerer::new(&mut region).lower_program(&program)?;

    // 2. The Metal pipeline, stopping at the object.
    let art = super::llvm_entry::emit_artifact(&lowered)?;

    // 3. Plan the output files.
    let out = PathBuf::from(out_path);
    let parent = out.parent().filter(|p| !p.as_os_str().is_empty());
    let object_only = out
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("o"));
    let object_path = if object_only {
        out.clone()
    } else {
        with_suffix(&out, "o")
    };
    let manifest_path = if object_only {
        with_suffix(&out, "jxma")
    } else {
        with_suffix(&out, "jxma")
    };
    if let Some(dir) = parent {
        std::fs::create_dir_all(dir).map_err(|e| format!("artifact output directory: {e}"))?;
    }

    // 3b. The JXGM GC stack map section (BASELINE F2 / C4): the artifact's
    //     own maps, re-encoded as image-side data and validated against the
    //     poll sites this artifact declares. Built and verified *before* a
    //     single byte is written, so a section this build would not accept
    //     stops the emission rather than shipping beside the object.
    let gc_section = artifact_gc_section(
        art.unwind.func_id,
        art.unwind.frame_size,
        &art.stack_maps,
    )?;
    let gc_section_bytes = encode_gc_stack_map_section(&gc_section)
        .map_err(|e| format!("GC stack map section encode failed: {e}"))?;

    // 3c. The section rides inside the object it describes. The LLVM emitter
    //     has no hook for it, so it is appended here as a plain ELF section
    //     surgery over the emitter's own bytes — a pure function of the input,
    //     so the artifact stays byte-reproducible.
    let object = append_gc_section_to_object(&art.object, &gc_section_bytes)?;

    // 3d. Read the section back off the finished object and validate it
    //     again, exactly as a loader would: the bytes on disk, nothing else.
    //     A section that cannot survive its own round trip is a refusal, not
    //     a warning.
    verify_object_gc_section(&object, &gc_section, &art.stack_maps)?;

    // 3e. The JXSM summaries section (C3/P9): one canonical record for the
    //     entry plus the whole-program world hash, derived from the object
    //     that was just finished and verified. It is built and *self-admitted*
    //     here, before a single byte is written, so a section this build
    //     would refuse stops the emission rather than shipping beside the
    //     object for a loader to discover later.
    let summaries = artifact_summaries(&art, &object);
    summaries
        .admit(&LoadingWorld::current())
        .map_err(|e| format!("cannot admit the artifact's own summaries section: {e}"))?;

    // 4. Write the object first: it is the input to the link and the bytes
    //    the manifest hashes.
    std::fs::write(&object_path, &object)
        .map_err(|e| format!("cannot write object `{}`: {e}", object_path.display()))?;

    // 5. Link a standalone executable, unless an object was asked for.
    let mut image_bytes: Vec<u8> = Vec::new();
    let mut linked = false;
    if !object_only {
        image_bytes = link_standalone(&object, &art.entry_symbol, art.entry_ret, &out)?;
        linked = true;
    }

    // 6. Manifest (C3): versioning, hashes, target/ABI identity, entry,
    //    extern symbols, stack maps, unwind facts.
    let source_hash: [u8; 32] = blake3::hash(source.as_bytes()).into();
    let entry_ret = match art.entry_ret {
        NativeScalar::I64 => ArtifactEntryRet::I64,
        NativeScalar::F64 => ArtifactEntryRet::F64,
    };
    let mut manifest = MetalArtifactManifest::new(
        target_triple(),
        art.entry_symbol.clone(),
        entry_ret,
        source_hash,
    );
    manifest.extern_symbols = art.extern_symbols.clone();
    manifest.stack_maps = art.stack_maps.clone();
    manifest.unwind_info = ArtifactUnwindInfo {
        func_id: art.unwind.func_id,
        frame_size: art.unwind.frame_size,
        spill_map: art.unwind.spill_map.clone(),
        gc_ref_offsets: art.unwind.gc_ref_offsets.clone(),
        continuation_links: art.unwind.continuation_links.clone(),
    };
    let image_slice: Option<&[u8]> = if linked { Some(&image_bytes) } else { None };
    // The hashes cover the object as written — the one carrying the section.
    manifest.finalize(&object, image_slice);
    // Optional signing: `JX_ARTIFACT_SIGN_KEY` is 64 hex chars (32 bytes).
    // Without it the manifest is simply unsigned and says so.
    if let Ok(hexkey) = std::env::var("JX_ARTIFACT_SIGN_KEY") {
        if let Some(key) = parse_hex_key(&hexkey) {
            manifest.sign(&key);
        }
    }
    // The JXSM summaries section rides in *section* form — the form
    // `MetalArtifactManifest::encode` itself writes, and the only one a
    // container that already carries a length word can be located by —
    // after the signed base and inside the GC trailer, which is the order
    // the uniform trailer walk expects and the order `Package::encode`
    // writes. Neither section is part of the signed message: both are
    // appended after signing, and their integrity is admission's own
    // re-derivation.
    //
    // The JXGM section then rides along as a self-locating trailer (F2): the
    // same body the object carries, appended after the signed manifest bytes
    // so a container written before the section existed decodes exactly as it
    // always did. The manifest's hashes cover the section-carrying object, so
    // neither half can be swapped without the other noticing.
    let mut manifest_bytes = manifest.encode();
    summaries::append_section(&mut manifest_bytes, &summaries);
    append_gc_stack_map_trailer(&mut manifest_bytes, &gc_section)
        .map_err(|e| format!("cannot append the GC stack map section: {e}"))?;
    std::fs::write(&manifest_path, &manifest_bytes)
        .map_err(|e| format!("cannot write manifest `{}`: {e}", manifest_path.display()))?;

    // 7. Optional deployment step: publish the package into an artifact cache
    //    so a later load can reuse it, narrowed by the corpus profile when one
    //    is named. Gated on two host variables and best effort by
    //    construction — every file above is already on disk, and nothing here
    //    can unwrite one.
    publish_to_cache(source, artifact_package(&art, &object, &manifest, &gc_section));

    Ok(ArtifactReport {
        artifact_path: if linked {
            out.to_string_lossy().into_owned()
        } else {
            String::new()
        },
        object_path: object_path.to_string_lossy().into_owned(),
        manifest_path: manifest_path.to_string_lossy().into_owned(),
        entry_symbol: art.entry_symbol,
        entry_ret: match art.entry_ret {
            NativeScalar::I64 => "i64".to_string(),
            NativeScalar::F64 => "f64".to_string(),
        },
        object_bytes: object.len(),
        image_bytes: if linked { image_bytes.len() } else { 0 },
        manifest_bytes: manifest_bytes.len(),
        extern_symbols: art.extern_symbols,
        stack_maps: art.stack_maps.len(),
        gc_section_bytes: gc_section_bytes.len(),
        linked,
    })
}

/// The environment variable that names a directory to publish the emitted
/// package into.
///
/// Off by default, and off means *nothing happens*: no directory is created,
/// no file is written, and no byte of the artifact changes. Publishing is a
/// deployment step a build asks for, never one it inherits — an AOT artifact
/// cache is keyed on content, so a build that did not ask for one must not be
/// given one, and a cache directory appearing beside an unrelated build would
/// be a surprise rather than a feature.
pub const ARTIFACT_CACHE_ENV: &str = "JX_ARTIFACT_CACHE";

/// The cacheable package one emission produces.
///
/// The Metal path ships a native object, not bytecode, so the package's
/// bytecode section is empty and its identity is the artifact's own: the
/// object bytes are the code a loader would install, the entry function's C4
/// machine maps are the variant's stack maps, and the JXGM section is the one
/// the object already carries. Every field is read off the artifact that was
/// just written — nothing here is invented, and nothing here is a claim about
/// the program. A package is a container; admission is what decides what may
/// be served from it.
///
/// The variant's `func_id` is the artifact's own, so the GC stack map section
/// still names a frame the package ships. That is what a cache's admission
/// requires of a section, and it is what lets a plan that drops that frame
/// drop the section with it rather than leave one nobody can check.
fn artifact_package(
    art: &crate::llvm_entry::MetalArtifact,
    object: &[u8],
    manifest: &MetalArtifactManifest,
    gc_section: &GcStackMapSection,
) -> Package {
    // The ABI fingerprint is the manifest's own: blake3 of the bytes that will
    // actually run. The package header and its one variant must agree on it,
    // and both are the artifact's rather than anything chosen here.
    let abi = manifest.abi_fingerprint;
    let mut package = Package::new(
        jx_ir::artifact::cache::world::current_target_triple(),
        abi,
    );
    package.native_variants.push(NativeVariant {
        func_id: art.unwind.func_id,
        // No bytecode: the Metal path compiles straight to the object, so a
        // `hash:`-keyed corpus profile has nothing to match and says so rather
        // than matching a hash nobody computed.
        bytecode_hash: [0; 32],
        summary_hashes: Vec::new(),
        target_features: TargetFeatures {
            arch: std::env::consts::ARCH.to_string(),
            // The backend tag the artifact itself records, and nothing else:
            // the object was emitted for this host's default target, so it
            // requires no CPU feature beyond the generator that built it. A
            // load-time capability check reads this list, and "needs nothing"
            // is the one claim that never refuses a unit the host can run.
            features: vec![format!("{BACKEND_TAG_PREFIX}{}", manifest.backend)],
        },
        abi_fingerprint: abi,
        code: object.to_vec(),
        relocations: Vec::new(),
        stack_maps: art.stack_maps.clone(),
        unwind_info: UnwindInfo {
            func_id: art.unwind.func_id,
            frame_size: art.unwind.frame_size,
            spill_map: art.unwind.spill_map.iter().copied().collect(),
            gc_ref_offsets: art.unwind.gc_ref_offsets.clone(),
            continuation_links: art.unwind.continuation_links.clone(),
        },
    });
    package.gc_stack_maps = Some(gc_section.clone());
    package.finalize();
    package
}

/// Publish the emitted package into an artifact cache, when the host asked
/// for one.
///
/// Two variables gate it and both must name something: [`ARTIFACT_CACHE_ENV`]
/// a directory, and [`SELECTION_PROFILE_ENV`] a corpus profile. With either
/// unset this does nothing at all — which is what keeps the default path
/// byte-identical, and what keeps a build that never mentioned a cache from
/// being given one.
///
/// The put is **last and best effort**. It runs after every artifact file is
/// on disk, and every failure — an unwritable directory, a malformed profile,
/// a budget refusal — is a named diagnostic on stderr rather than a failed
/// emission. A cache decides what a *later load* may reuse; refusing to ship
/// an artifact because one is unavailable would trade a working deployment for
/// a faster future one.
///
/// The package goes through [`ArtifactCache::put_with_selection`], so the
/// corpus profile narrows which native variants are recorded: a function the
/// corpus never ran ships no unit and runs on JX-VM bytecode, which is correct
/// rather than failed. A profile is a cost hint and never a proof — the
/// narrowed package goes through the same version limits, structural
/// validation, authentication, summaries admission and GC stack map admission
/// every other put goes through, and nothing recorded here can make a later
/// read a hit.
fn publish_to_cache(source: &str, package: Package) {
    let root = match std::env::var(ARTIFACT_CACHE_ENV) {
        Ok(raw) if !raw.trim().is_empty() => PathBuf::from(raw),
        _ => return,
    };
    // The corpus profile is the other half of the gate. Without one there is
    // no plan to narrow by, and an unnarrowed put is a different — larger —
    // decision than the one this path was wired to make.
    match std::env::var(SELECTION_PROFILE_ENV) {
        Ok(raw) if !raw.trim().is_empty() => {}
        _ => return,
    }

    let mut cache = match ArtifactCache::new(root.clone()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("jx: artifact cache `{}`: {e}", root.display());
            return;
        }
    };
    // The entry records the program it was built for, so a later load is
    // measured against the same source rather than against a zeroed key.
    let source_hash: [u8; 32] = blake3::hash(source.as_bytes()).into();
    cache.set_source_hash(source_hash);
    cache.set_abi_fingerprint(package.header.abi_fingerprint);

    match cache.put_with_selection(package) {
        Ok(()) => {}
        // The cache already holds exactly this package. The content hash
        // covers bytecode and metadata, which narrowing never touches, so a
        // second emission of the same program is the same entry: the end
        // state the first one asked for, not a failure.
        Err(CacheError::AlreadyExists) => {}
        Err(e) => eprintln!("jx: artifact cache `{}`: {e}", root.display()),
    }
}

/// Build the JXGM GC stack map section for one artifact, fail-closed.
///
/// The maps are the artifact's own C4 machine maps; the section is the same
/// description re-encoded as image-side data, with hashes, and validated
/// against the poll sites the artifact declares. A section that covers fewer
/// sites than the manifest declares would let the collector stop at a PC with
/// no map, so under-coverage is a refusal here rather than a defect a loader
/// discovers later.
fn artifact_gc_section(
    func_id: u32,
    frame_size: u32,
    maps: &[StackMap],
) -> Result<GcStackMapSection, String> {
    let section = gc_stack_map_section_from_artifact(func_id, frame_size, maps);
    verify_gc_stack_map_section(&section, frame_size, &GcPollSites::from_artifact(maps))
        .map_err(|e| format!("GC stack map section refused: {e}"))?;
    Ok(section)
}

// ---------------------------------------------------------------------------
// The C3/P9 summaries section
// ---------------------------------------------------------------------------

/// The `jx_rt_*` runtime-helper family an artifact's own image carries.
const RUNTIME_HELPER_PREFIX: &str = "jx_rt_";

/// The failure exit the generated code takes when a guard fails or a helper
/// refuses.
const TRAP_SYMBOL: &str = "jx_trap";

/// The IR type an artifact completion denotes in a summary.
///
/// The artifact gates admit exactly two completions — `i64` and `f64` — and
/// no parameters, so only those two are reachable in a shipped artifact.
fn summary_type(ret: NativeScalar) -> Type {
    match ret {
        NativeScalar::I64 => Type::I64 { range: None },
        NativeScalar::F64 => Type::F64,
    }
}

/// Whether the object's own symbol table names a symbol `want` accepts.
///
/// The finished object is the packager's only view of the compiled unit, so
/// its symbol table is where the artifact's account of itself is read from.
/// A table that cannot be read proves nothing, so the answer is `true` — the
/// wider value — rather than a silence nothing established.
fn object_names(object: &[u8], want: impl Fn(&str) -> bool) -> bool {
    let Ok(secs) = jx_ir::backend::llvm::elf_sections(object) else {
        return true;
    };
    match jx_ir::backend::llvm::elf_symbols(object, &secs) {
        Ok(syms) => syms.iter().any(|s| want(&s.name)),
        Err(_) => true,
    }
}

/// The effects the entry's own artifact implies, derived rather than assumed.
///
/// The packager runs *after* code generation: it holds the finished object,
/// the entry's signature, the C4 machine maps and the frame facts — not the
/// machine ops that produced them. So each flag is read off the artifact's
/// own account of itself, and every one is derived in the safe direction: a
/// summary that claimed less than the shipped code does is the unsound one.
///
/// * **Memory.** The unit's loads and stores are inside the object and cannot
///   be enumerated from here, so both sets are `top` — the value that is true
///   of every compiled unit.
/// * **Allocation and throwing.** The artifact's own runtime is linked into
///   the image, and a unit that carries it can reach it: `jx_rt_alloc_object`
///   is the object program's allocator, and `jx_trap` is the failure exit a
///   refused helper or a failed guard takes. An exceptional or deopt
///   continuation resumes in the generic path, which may throw too.
/// * **Safepoints.** The C4 machine maps are captured *at* each poll site,
///   so the artifact's own map list is its statement about where it polls.
/// * **Calls.** An admitted artifact imports no runtime helper — the
///   emit-time gate refuses one — so every reference the object carries
///   resolves inside the image, and no host call is recorded. The artifact's
///   own runtime is neither user code nor a host call.
fn artifact_effect_summary(art: &crate::llvm_entry::MetalArtifact, object: &[u8]) -> EffectSummary {
    let carries_runtime = object_names(object, |n| {
        n.starts_with(RUNTIME_HELPER_PREFIX) || n == TRAP_SYMBOL
    });
    let mut e = EffectSummary::pure();
    e.reads = LocationSet::top();
    e.writes = LocationSet::top();
    e.may_allocate = carries_runtime;
    e.may_throw = carries_runtime
        || art.unwind.continuation_links.iter().any(|l| {
            matches!(l.kind, ContKind::Exception | ContKind::Deopt)
        });
    e.may_safepoint = !art.stack_maps.is_empty();
    // No host call: the gate refuses an object that still imports a runtime
    // helper, so an admitted artifact's references all resolve inside the
    // image. Recorded from the artifact's own (empty) extern list rather than
    // assumed.
    e.may_call_host = !art.extern_symbols.is_empty();
    e
}

/// The C3/P9 summaries section a Metal artifact carries.
///
/// One canonical [`SummaryRecord`] for the entry plus the whole-program
/// `world_hash` derived from it — the same section the Cranelift emitter
/// attaches, so an LLVM artifact and a Cranelift one are admitted by the same
/// rules instead of by a backend-specific one.
///
/// What the record describes is the unit this container actually ships: the
/// entry function, the signature the artifact gates admitted, the effects its
/// own artifact data implies, the size of the code a loader would install,
/// and the world it was built against. Three choices are deliberate:
///
/// * **`bytecode_hash` covers the object as written.** A standalone artifact
///   carries no bytecode; the object is the thing the summary describes — the
///   one the manifest hashes, GC section included — and hashing it means two
///   summaries agree exactly when the code they describe agrees.
/// * **No call-graph edges.** The record declares no callees rather than
///   declaring edges it cannot close: a standalone artifact is one compiled
///   unit, and the trailer walk refuses a package whose closure names a
///   callee with no record. An edge list that stopped at the entry would be
///   a *partial* closure, which is the thing F6 forbids.
/// * **`WorldDeps::current()`.** The world this build produces code for. A
///   default-constructed `WorldDeps` is *unrecorded* (ABI version 0) and is
///   never admissible, so recording the real one is what makes the section
///   load-bearing rather than decorative.
///
/// The section is built before anything is written, so a section this build
/// would not admit stops the emission rather than shipping beside the object.
fn artifact_summaries(
    art: &crate::llvm_entry::MetalArtifact,
    object: &[u8],
) -> ArtifactSummaries {
    let plain = FunctionSummary {
        func_id: SummaryFuncId(0),
        name: art.entry_symbol.clone(),
        // The deployment shim declares the entry `(void)` and the artifact
        // gates refuse a parameterised one, so the signature is empty.
        param_types: Vec::new(),
        return_type: summary_type(art.entry_ret),
        effects: artifact_effect_summary(art, object),
        facts: Vec::new(),
        bytecode_hash: *blake3::hash(object).as_bytes(),
        summary_hash: [0u8; 32],
    };
    let extras = SummaryExtras {
        callees: Vec::new(),
        code_size_estimate: object.len() as u64,
        world: WorldDeps::current(),
    };
    // `from_records` canonicalizes and seals the record and derives the
    // whole-program world hash from the resulting package, so a section built
    // here is exactly the section admission re-derives.
    ArtifactSummaries::from_records([SummaryRecord::from_summary(&plain, &extras)])
}

/// ELF64 little-endian header fields this surgery reads.
mod elf {
    pub const EHDR_SIZE: usize = 64;
    pub const SHDR_SIZE: usize = 64;
    /// `e_type`.
    pub const E_TYPE: usize = 0x10;
    /// `e_shoff`.
    pub const E_SHOFF: usize = 0x28;
    /// `e_shentsize`.
    pub const E_SHENTSIZE: usize = 0x3a;
    /// `e_shnum`.
    pub const E_SHNUM: usize = 0x3c;
    /// `e_shstrndx`.
    pub const E_SHSTRNDX: usize = 0x3e;
    /// `sh_name`.
    pub const SH_NAME: usize = 0x00;
    /// `sh_type`.
    pub const SH_TYPE: usize = 0x04;
    /// `sh_offset`.
    pub const SH_OFFSET: usize = 0x18;
    /// `sh_size`.
    pub const SH_SIZE: usize = 0x20;
    /// `sh_addralign`.
    pub const SH_ADDRALIGN: usize = 0x30;
    pub const SHT_PROGBITS: u32 = 1;
    pub const SHT_STRTAB: u32 = 3;
    pub const ET_REL: u16 = 1;
    /// `SHN_XINDEX`: extended section numbering, which this surgery refuses.
    pub const SHN_XINDEX: u16 = 0xffff;
}

fn elf_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn elf_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn elf_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().expect("eight bytes"))
}

/// The section name as a NUL-terminated C string at `off` in the string
/// table, or `None` when it does not terminate inside the table.
fn strtab_name(strtab: &[u8], off: usize) -> Option<&str> {
    if off >= strtab.len() {
        return None;
    }
    let rest = &strtab[off..];
    let end = rest.iter().position(|&b| b == 0)?;
    std::str::from_utf8(&rest[..end]).ok()
}

/// Append `section` to a relocatable ELF64 object as its
/// [`GC_STACK_MAP_SECTION_NAME`] section.
///
/// The LLVM object emitter has no hook for a metadata section, so the bytes
/// are appended here, after emission. The transform is a pure function of the
/// input: no timestamps, no paths, no ordering that depends on anything but
/// the object and the section, so the artifact stays byte-reproducible.
///
/// The layout produced is the ordinary one a writer would emit: the old
/// section-header table stays last in the file, the new section is appended
/// after the old string table's bytes (which remain where they were, so every
/// existing `sh_name` offset still resolves), and the string table header is
/// re-pointed at the extended blob.
///
/// Refusals — never a best effort — cover everything that would make the
/// result not a well-formed object: a non-ELF64-LE input, an executable
/// rather than a relocatable object, extended section numbering, a section
/// table that is not the last thing in the file, a string table that is not
/// one, a name that does not resolve, and an object that already carries the
/// section.
fn append_gc_section_to_object(object: &[u8], section: &[u8]) -> Result<Vec<u8>, String> {
    if object.len() < elf::EHDR_SIZE {
        return Err("GC stack map section: object is too small to be ELF64".into());
    }
    if &object[0..4] != b"\x7fELF" {
        return Err("GC stack map section: object is not an ELF file".into());
    }
    if object[4] != 2 || object[5] != 1 {
        return Err("GC stack map section: object is not ELF64 little-endian".into());
    }
    if elf_u16(object, elf::E_TYPE) != elf::ET_REL {
        return Err("GC stack map section: object is not a relocatable object".into());
    }
    let shentsize = elf_u16(object, elf::E_SHENTSIZE) as usize;
    if shentsize != elf::SHDR_SIZE {
        return Err(format!(
            "GC stack map section: unexpected ELF64 section header size {shentsize}"
        ));
    }
    let shnum = elf_u16(object, elf::E_SHNUM) as usize;
    let shstrndx = elf_u16(object, elf::E_SHSTRNDX) as usize;
    if shnum == 0 || shnum == elf::SHN_XINDEX as usize {
        return Err("GC stack map section: extended section numbering is not supported".into());
    }
    if shstrndx == elf::SHN_XINDEX as usize || shstrndx >= shnum {
        return Err("GC stack map section: the object has no section header string table".into());
    }
    let shoff = elf_u64(object, elf::E_SHOFF) as usize;
    let table_end = shoff
        .checked_add(shnum.checked_mul(shentsize).ok_or("GC stack map section: overflow")?)
        .ok_or("GC stack map section: overflow")?;
    if table_end != object.len() {
        return Err(
            "GC stack map section: the section header table is not the last thing in the object"
                .into(),
        );
    }

    // The string table every `sh_name` resolves against.
    let strtab_hdr = shoff + shstrndx * shentsize;
    if elf_u32(object, strtab_hdr + elf::SH_TYPE) != elf::SHT_STRTAB {
        return Err("GC stack map section: e_shstrndx does not name a string table".into());
    }
    let strtab_off = elf_u64(object, strtab_hdr + elf::SH_OFFSET) as usize;
    let strtab_size = elf_u64(object, strtab_hdr + elf::SH_SIZE) as usize;
    let strtab_end = strtab_off
        .checked_add(strtab_size)
        .ok_or("GC stack map section: overflow")?;
    if strtab_end > shoff {
        return Err("GC stack map section: the string table is not inside the object".into());
    }
    let strtab = &object[strtab_off..strtab_end];

    // No section may already carry the name: appending a second one would
    // leave a loader guessing which is authoritative.
    for i in 0..shnum {
        let hdr = shoff + i * shentsize;
        let name_off = elf_u32(object, hdr + elf::SH_NAME) as usize;
        if strtab_name(strtab, name_off) == Some(GC_STACK_MAP_SECTION_NAME) {
            return Err(format!(
                "GC stack map section: the object already carries a `{GC_STACK_MAP_SECTION_NAME}` section"
            ));
        }
    }

    // The extended string table: the old bytes verbatim (so every existing
    // name offset is unchanged) plus the new name at the old end.
    let mut new_strtab = Vec::with_capacity(strtab_size + GC_STACK_MAP_SECTION_NAME.len() + 1);
    new_strtab.extend_from_slice(strtab);
    let new_name_off = strtab_size as u32;
    new_strtab.extend_from_slice(GC_STACK_MAP_SECTION_NAME.as_bytes());
    new_strtab.push(0);

    // The section bytes, zero-padded to an 8-byte boundary so the header
    // table that follows starts aligned. `sh_size` is the unpadded length.
    let mut padded = section.to_vec();
    while padded.len() % 8 != 0 {
        padded.push(0);
    }
    let section_off = shoff + new_strtab.len();
    let new_shoff = section_off + padded.len();

    let mut out = Vec::with_capacity(new_shoff + (shnum + 1) * shentsize);
    out.extend_from_slice(&object[..shoff]);
    out.extend_from_slice(&new_strtab);
    out.extend_from_slice(&padded);

    // The section header table: the old entries verbatim, the string table's
    // entry re-pointed at the extended blob, and one new entry at the end.
    for i in 0..shnum {
        let hdr = &object[shoff + i * shentsize..shoff + (i + 1) * shentsize];
        if i == shstrndx {
            let mut patched = hdr.to_vec();
            patched[elf::SH_OFFSET..elf::SH_OFFSET + 8]
                .copy_from_slice(&(shoff as u64).to_le_bytes());
            patched[elf::SH_SIZE..elf::SH_SIZE + 8]
                .copy_from_slice(&(new_strtab.len() as u64).to_le_bytes());
            out.extend_from_slice(&patched);
        } else {
            out.extend_from_slice(hdr);
        }
    }
    let mut hdr = [0u8; elf::SHDR_SIZE];
    hdr[elf::SH_NAME..elf::SH_NAME + 4].copy_from_slice(&new_name_off.to_le_bytes());
    hdr[elf::SH_TYPE..elf::SH_TYPE + 4].copy_from_slice(&elf::SHT_PROGBITS.to_le_bytes());
    // sh_flags = 0: metadata, not loaded. sh_addr = 0, sh_link = sh_info = 0.
    hdr[elf::SH_OFFSET..elf::SH_OFFSET + 8].copy_from_slice(&(section_off as u64).to_le_bytes());
    hdr[elf::SH_SIZE..elf::SH_SIZE + 8].copy_from_slice(&(section.len() as u64).to_le_bytes());
    hdr[elf::SH_ADDRALIGN..elf::SH_ADDRALIGN + 8].copy_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(&hdr);

    // The header's own view of the table: moved, and one entry longer.
    out[elf::E_SHOFF..elf::E_SHOFF + 8].copy_from_slice(&(new_shoff as u64).to_le_bytes());
    out[elf::E_SHNUM..elf::E_SHNUM + 2]
        .copy_from_slice(&((shnum + 1) as u16).to_le_bytes());
    Ok(out)
}

/// Read the GC stack map section back off an object and validate it, exactly
/// as a loader would: the bytes on disk and nothing else.
///
/// The section must decode strictly, must satisfy every verifier rule against
/// the sites the artifact declares, and must be *the* section that was built
/// — a round trip that silently produced different bytes would mean the
/// surgery wrote something other than what it was given.
fn verify_object_gc_section(
    object: &[u8],
    expected: &GcStackMapSection,
    maps: &[StackMap],
) -> Result<(), String> {
    use jx_ir::backend::llvm::emit::elf_sections;
    let secs = elf_sections(object).map_err(|e| format!("GC section read-back: {e}"))?;
    let sec = secs
        .iter()
        .find(|s| s.name == GC_STACK_MAP_SECTION_NAME)
        .ok_or_else(|| {
            format!(
                "GC section read-back: the object carries no `{GC_STACK_MAP_SECTION_NAME}` section"
            )
        })?;
    if sec.sh_type != elf::SHT_PROGBITS {
        return Err(format!(
            "GC section read-back: `{GC_STACK_MAP_SECTION_NAME}` is not a PROGBITS section"
        ));
    }
    let end = sec
        .offset
        .checked_add(sec.size)
        .ok_or("GC section read-back: offset overflow")?;
    let bytes = object
        .get(sec.offset..end)
        .ok_or_else(|| "GC section read-back: the section runs past the end of the object".to_string())?;
    let back = jx_ir::backend::llvm::gc::decode_gc_stack_map_section(bytes)
        .map_err(|e| format!("GC section read-back: {e}"))?;
    verify_gc_stack_map_section(&back, expected.frame_size, &GcPollSites::from_artifact(maps))
        .map_err(|e| format!("GC section read-back: {e}"))?;
    if back != *expected {
        return Err(
            "GC section read-back: the section on disk is not the section that was built".into(),
        );
    }
    Ok(())
}

/// `<path>` with its final extension replaced by `ext`.
fn with_suffix(path: &Path, ext: &str) -> PathBuf {
    let mut s = path.as_os_str().to_string_lossy().into_owned();
    // Strip a trailing extension, if any, then append.
    if let Some(dot) = s.rfind('.') {
        let slash = s.rfind('/').map(|i| i + 1).unwrap_or(0);
        if dot > slash {
            s.truncate(dot);
        }
    }
    s.push('.');
    s.push_str(ext);
    PathBuf::from(s)
}

/// The LLVM target triple the object was emitted for.
fn target_triple() -> String {
    #[cfg(feature = "llvm-backend")]
    {
        use inkwell::targets::TargetMachine;
        TargetMachine::get_default_triple().to_string()
    }
    #[cfg(not(feature = "llvm-backend"))]
    {
        String::new()
    }
}

/// Link `object` plus the generated shim into a standalone executable.
///
/// The only external tool used is a C compiler acting as a *linker*; no
/// LLVM component is involved, and nothing LLVM-linked ends up in the
/// image. A missing or failing linker is a clear emit-time error, never a
/// silently broken artifact.
///
/// Three inputs, in a fixed order: the deployment shim (`main` plus the
/// completion-value renderer), the guest object, and the runtime-helper
/// support object. The third is what makes the image self-contained for the
/// `jx_rt_*` family members the guest object cannot define — see
/// [`RUNTIME_SUPPORT_OBJECT_NAME`] and the module header's rule 2.
///
/// Determinism: the shim is written under a **fixed** name inside a
/// per-call scratch directory, and the toolchain runs with that directory
/// as its working directory and the file named relatively. The name a
/// translation unit is given on the command line is the name `cc` records
/// as an `STT_FILE` symbol and the linker copies into the image's
/// `.strtab`, so a pid- or clock-derived name would put a process-local
/// value into the artifact's bytes. The directory is removed afterwards,
/// so nothing survives the call but the image itself.
fn link_standalone(
    object: &[u8],
    entry_symbol: &str,
    ret: NativeScalar,
    out: &Path,
) -> Result<Vec<u8>, String> {
    let dir = link_scratch_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("artifact scratch directory: {e}"))?;
    let cleanup = || {
        let _ = std::fs::remove_dir_all(&dir);
    };
    let shim = dir.join(SHIM_SOURCE_NAME);
    if let Err(e) = std::fs::write(&shim, shim_source(entry_symbol, ret)) {
        cleanup();
        return Err(format!("cannot write deployment shim: {e}"));
    }
    let obj = dir.join(GUEST_OBJECT_NAME);
    if let Err(e) = std::fs::write(&obj, object) {
        cleanup();
        return Err(format!("cannot write link input: {e}"));
    }

    // The runtime-helper support object: the `jx_rt_*` family members with no
    // implementation of their own. The guest object cannot carry them — the
    // emit-time gate refuses an object that imports one — so the image gets
    // them here instead, as weak decliners that refuse (and therefore trap)
    // rather than leave a reference nothing resolves. Compiled once per
    // process by `backend::elf`, which is also what the `-o` path merges in,
    // so both images carry the same definition of the family.
    let support_bytes = match jx_ir::backend::elf::runtime_support_shim_object() {
        Ok(b) => b,
        Err(e) => {
            cleanup();
            return Err(format!("cannot compile the runtime-helper support TU: {e}"));
        }
    };
    let support = dir.join(RUNTIME_SUPPORT_OBJECT_NAME);
    if let Err(e) = std::fs::write(&support, support_bytes) {
        cleanup();
        return Err(format!("cannot write the runtime-helper support object: {e}"));
    }

    // The output is named absolutely: the toolchain runs with `dir` as its
    // working directory, so a relative `-o` would land inside the scratch
    // directory instead of where the caller asked for the artifact. The
    // output name is not recorded in any symbol table, so it costs nothing
    // in reproducibility.
    let out_abs = std::path::absolute(out)
        .map_err(|e| format!("cannot resolve the artifact output path: {e}"))?;

    let mut last_err = String::new();
    for cc in linker_candidates() {
        let mut cmd = Command::new(&cc);
        cmd.arg("-O2")
            .arg("-o")
            .arg(&out_abs)
            // Relative names, resolved against `current_dir`: the `STT_FILE`
            // symbol records exactly the string given here, so it must be
            // the fixed name rather than a path carrying the scratch
            // directory (which would be just as process-local).
            .arg(SHIM_SOURCE_NAME)
            .arg(GUEST_OBJECT_NAME)
            // After the guest object, before the libraries: the support
            // object only *defines* weak symbols, so its position cannot
            // change what resolves, only where the bytes land — and a fixed
            // position is what keeps two links of the same program identical.
            .arg(RUNTIME_SUPPORT_OBJECT_NAME)
            .arg("-lm")
            .current_dir(&dir);
        match cmd.output() {
            Ok(o) if o.status.success() => {
                let bytes = match std::fs::read(&out_abs) {
                    Ok(b) => b,
                    Err(e) => {
                        cleanup();
                        return Err(format!("linked artifact vanished before read: {e}"));
                    }
                };
                cleanup();
                return Ok(bytes);
            }
            Ok(o) => {
                last_err = format!(
                    "`{}` failed: {}",
                    cc,
                    String::from_utf8_lossy(&o.stderr).trim()
                );
            }
            Err(e) => {
                last_err = format!("`{}` could not be run: {e}", cc);
            }
        }
    }
    cleanup();
    Err(format!(
        "cannot link a standalone Metal artifact (no working C linker; set $CC): {last_err}"
    ))
}

/// Parse a 64-hex-character signing key.
fn parse_hex_key(s: &str) -> Option<[u8; 32]> {
    let s = s.trim();
    if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut key = [0u8; 32];
    for (i, chunk) in s.as_bytes().chunks(2).enumerate() {
        let hi = (chunk[0] as char).to_digit(16)?;
        let lo = (chunk[1] as char).to_digit(16)?;
        key[i] = (hi << 4 | lo) as u8;
    }
    Some(key)
}

/// Human-readable one-line summary, printed by the driver on a successful
/// emission. Deliberately terse: the manifest is the machine-readable form.
pub fn describe(r: &ArtifactReport) -> String {
    if r.linked {
        format!(
            "metal artifact: {} (entry={} ret={}) object={}B image={}B manifest={}B ({}) externs={} stackmaps={} gcstackmaps={}B",
            r.artifact_path,
            r.entry_symbol,
            r.entry_ret,
            r.object_bytes,
            r.image_bytes,
            r.manifest_bytes,
            r.manifest_path,
            r.extern_symbols.len(),
            r.stack_maps,
            r.gc_section_bytes
        )
    } else {
        format!(
            "metal object: {} (entry={} ret={}) object={}B manifest={}B ({}) externs={} stackmaps={} gcstackmaps={}B",
            r.object_path,
            r.entry_symbol,
            r.entry_ret,
            r.object_bytes,
            r.manifest_bytes,
            r.manifest_path,
            r.extern_symbols.len(),
            r.stack_maps,
            r.gc_section_bytes
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shim_declares_the_entry_with_the_right_c_type() {
        let i = shim_source("jx_func_3", NativeScalar::I64);
        assert!(i.contains("extern long long jx_func_3(void);"));
        assert!(i.contains("printf(\"%lld\\n\", v);"));
        assert!(i.contains("int main(void)"));
        let f = shim_source("jx_func_7", NativeScalar::F64);
        assert!(f.contains("extern double jx_func_7(void);"));
        assert!(f.contains("jx_format_f64(v)"));
        // No stray format placeholders from the template itself.
        assert!(!f.contains("{decl}") && !f.contains("{call}"));
    }

    /// The link's file names are fixed; only the directory is unique.
    ///
    /// A pid or clock reading in a file name reaches the linked image's
    /// `.strtab` as an `STT_FILE` symbol, so the artifact's bytes would
    /// depend on which process linked it. Uniqueness must come from the
    /// scratch directory instead.
    #[test]
    fn the_link_scratch_names_are_fixed_and_the_directory_is_unique() {
        let a = link_scratch_dir();
        let b = link_scratch_dir();
        assert_ne!(a, b, "two links must not share a scratch directory");
        for name in [SHIM_SOURCE_NAME, GUEST_OBJECT_NAME] {
            assert!(
                !name.contains(&std::process::id().to_string()),
                "`{name}` carries the pid"
            );
        }
        assert_eq!(a.join(SHIM_SOURCE_NAME).file_name().unwrap(), "jx_shim.c");
        assert_eq!(a.join(GUEST_OBJECT_NAME).file_name().unwrap(), "jx_guest.o");
        // The names are relative, so the toolchain run with `current_dir(dir)`
        // records exactly them and not a path carrying the directory.
        assert!(Path::new(SHIM_SOURCE_NAME).is_relative());
        assert!(Path::new(GUEST_OBJECT_NAME).is_relative());
    }

    #[test]
    fn with_suffix_replaces_the_last_extension_only() {
        assert_eq!(
            with_suffix(Path::new("/tmp/out.bin"), "o"),
            PathBuf::from("/tmp/out.o")
        );
        assert_eq!(
            with_suffix(Path::new("/tmp/dir.d/out"), "jxma"),
            PathBuf::from("/tmp/dir.d/out.jxma")
        );
        assert_eq!(with_suffix(Path::new("out"), "o"), PathBuf::from("out.o"));
    }

    /// The package one emission produces is admissible exactly as built.
    ///
    /// Built from a synthetic artifact rather than a real emission so the test
    /// costs no compile: what it pins is the *shape*. The variant carries the
    /// object bytes, the artifact's own machine maps and the artifact's own
    /// `func_id`; the package validates; and its GC stack map section is one
    /// admission accepts against the frame it names. A cache must never have
    /// to repair what a producer handed it.
    #[test]
    fn the_cache_package_is_admissible_as_built() {
        let object = vec![0x7fu8, b'E', b'L', b'F', 0x02, 0x01, 0x01];
        let maps = vec![
            StackMap {
                pc: jx_ir::vm::bytecode::Pc::new(0, 0),
                live_gc_refs: Vec::new(),
            },
            StackMap {
                pc: jx_ir::vm::bytecode::Pc::new(0, 3),
                live_gc_refs: Vec::new(),
            },
        ];
        let art = crate::llvm_entry::MetalArtifact {
            object: object.clone(),
            entry_symbol: "jx_func_1".into(),
            entry_ret: NativeScalar::I64,
            extern_symbols: Vec::new(),
            stack_maps: maps.clone(),
            unwind: ArtifactUnwindInfo {
                func_id: 1,
                frame_size: 32,
                spill_map: vec![(7, 8)],
                gc_ref_offsets: vec![16],
                continuation_links: Vec::new(),
            },
        };
        let mut manifest = MetalArtifactManifest::new(
            "x86_64-unknown-linux-gnu".into(),
            "jx_func_1".into(),
            ArtifactEntryRet::I64,
            [9u8; 32],
        );
        manifest.backend = "llvm".into();
        manifest.finalize(&object, None);
        let section = artifact_gc_section(art.unwind.func_id, art.unwind.frame_size, &maps)
            .expect("the section verifies");

        let pkg = artifact_package(&art, &object, &manifest, &section);

        // Structurally valid, with no repair needed on the way in.
        jx_ir::artifact::validate::validate_package(&pkg)
            .expect("the package validates as built");
        // The variant is the artifact: same bytes, same maps, same frame.
        assert_eq!(pkg.native_variants.len(), 1);
        let nv = &pkg.native_variants[0];
        assert_eq!(nv.code, object);
        assert_eq!(nv.stack_maps, maps);
        assert_eq!(nv.unwind_info.frame_size, 32);
        assert_eq!(nv.unwind_info.func_id, 1);
        assert_eq!(nv.abi_fingerprint, pkg.header.abi_fingerprint);
        // The backend tag is the artifact's own, so a load recovers the
        // generator that built it rather than guessing.
        assert_eq!(nv.target_features.features, vec![format!("backend={}", manifest.backend)]);
        // The section names a frame this package ships, and it is the section
        // that was verified — which is what makes a plan that drops the frame
        // drop the section with it.
        let carried = pkg.gc_stack_maps.as_ref().expect("the section rides along");
        assert_eq!(carried.func_id, nv.func_id);
        assert_eq!(carried, &section);
        verify_gc_stack_map_section(
            carried,
            nv.unwind_info.frame_size,
            &GcPollSites::from_artifact(&nv.stack_maps),
        )
        .expect("admission accepts the section against the frame it names");
        // The target triple is the one the artifact layer validates against,
        // not the LLVM spelling.
        assert_eq!(
            pkg.header.target_triple,
            jx_ir::artifact::cache::world::current_target_triple()
        );
        // Deterministic: the same artifact produces the same package.
        assert_eq!(artifact_package(&art, &object, &manifest, &section), pkg);
    }

    #[test]
    fn hex_key_parsing_is_strict() {
        assert!(parse_hex_key(&"00".repeat(32)).is_some());
        assert!(parse_hex_key("nope").is_none());
        assert!(parse_hex_key(&"ab".repeat(31)).is_none());
        assert!(parse_hex_key(&"ab".repeat(33)).is_none());
    }

    #[test]
    fn manifest_container_round_trips_and_detects_tampering() {
        let mut m = MetalArtifactManifest::new(
            "x86_64-unknown-linux-gnu".into(),
            "jx_func_0".into(),
            ArtifactEntryRet::F64,
            [7u8; 32],
        );
        m.finalize(&[1, 2, 3], Some(&[4, 5, 6]));
        let bytes = m.encode();
        let back = MetalArtifactManifest::decode(&bytes).expect("decodes");
        assert_eq!(back, m);
        assert!(back.has_image());
        assert!(back.check_hashes(&[1, 2, 3], Some(&[4, 5, 6])).is_ok());
        // A one-byte edit of the object the manifest describes must fail.
        assert!(back.check_hashes(&[1, 2, 4], Some(&[4, 5, 6])).is_err());
        // A truncated container must fail closed, not panic.
        assert!(MetalArtifactManifest::decode(&bytes[..8]).is_err());
        // A bad magic must fail closed.
        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert!(MetalArtifactManifest::decode(&bad).is_err());
        // Version mismatch must fail closed.
        let mut v = bytes.clone();
        v[4] = 99;
        assert!(MetalArtifactManifest::decode(&v).is_err());
    }

    #[test]
    fn manifest_signature_binds_the_hashes() {
        let key = [0x5au8; 32];
        let mut m = MetalArtifactManifest::new(
            "x86_64-unknown-linux-gnu".into(),
            "jx_func_1".into(),
            ArtifactEntryRet::I64,
            [1u8; 32],
        );
        m.finalize(&[9; 8], None);
        assert!(m.verify_signature(&key).is_err(), "unsigned must not verify");
        m.sign(&key);
        assert!(m.verify_signature(&key).is_ok());
        // Re-encoding preserves the signature.
        let back = MetalArtifactManifest::decode(&m.encode()).expect("decodes");
        assert!(back.verify_signature(&key).is_ok());
        // A different key must not verify.
        assert!(back.verify_signature(&[0u8; 32]).is_err());
        // Editing any hashed field invalidates it.
        let mut tampered = back.clone();
        tampered.object_hash = [0u8; 32];
        assert!(tampered.verify_signature(&key).is_err());
    }
}