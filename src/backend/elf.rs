// JX-IR standalone ELF emission -- Phase 13, the `-o` path.
//
// `jx file.js` compiles JS to x86-64 machine code and runs it in memory. `jx
// file.js -o file` writes that same machine code into a standalone, static
// Linux x86-64 executable so `./file` prints exactly what `jx file.js` prints.
//
// The ELF header, program headers and section headers are written BY HAND here
// (no linker, no external crate). The only external tool is `cc`, used at
// emission time to compile the checked-in `runtime.c` -- together with the
// embedded runtime-helper support TU, `RUNTIME_SUPPORT_SHIM_SOURCE`, which
// gives the `jx_rt_*` family a definition inside the image -- into one
// relocatable object; this module then parses that object and links it -- a
// mini-linker:
//   * place the runtime's .text/.rodata/.data/.bss after the JS code;
//   * apply the object's own rip-relative relocations for that placement;
//   * rewrite every absolute address the backend baked into the JS code (the
//     `extern "sysv64"` helper addresses, the GC poll flag/stub, the
//     prototype-mutate hook and the `JX_STACK_LIMIT` static) to the matching
//     runtime symbol;
//   * carry the SPP out-of-line bodies a certified-`Doall` loop calls through
//     `jxrt_parallel_for` as a `.jx.spp` section inside the executable segment
//     — recovered from the driver process's own mappings, with their baked
//     addresses rewritten to the image's — and refuse a program whose bodies
//     cannot be carried exactly;
//   * fill the JS code's `FuncAddr`/`GlobalBase` holes with the executable's
//     own addresses.
//
// Memory layout (non-PIE, base 0x400000):
//   seg 1  R+X   ELF header + phdrs + runtime .text + every JS function's code
//                + every SPP out-of-line body (`.jx.spp`, code and constant
//                pool together: the pool is read, never written)
//   seg 2  R+O   runtime .rodata (its string literals)
//   seg 3  R+W   runtime .data + every JS function's constant pool (the pool
//                carries the writable bump heap, so it is RW not RO) + globals
//   seg 4  R+W   runtime .bss (JX_STACK_LIMIT, zero => recursion guard off)
// Each function's code references its own pool rip-relatively; because the pool
// is placed in a different segment, those references are re-resolved here from
// the `data_relocs` the backend recorded.

use crate::ssa::braun::CompiledCode;
use std::sync::OnceLock;

const BASE: u64 = 0x400000;
const PAGE: u64 = 0x1000;

// ELF64 ident / types.
const ET_EXEC: u16 = 2;
const EM_X86_64: u16 = 62;
const PT_LOAD: u32 = 1;
const PF_X: u32 = 1;
const PF_W: u32 = 2;
const PF_R: u32 = 4;
const SHT_PROGBITS: u32 = 1;
const SHT_NOBITS: u32 = 8;
const SHT_STRTAB: u32 = 3;
const SHF_WRITE: u64 = 1;
const SHF_ALLOC: u64 = 2;
const SHF_EXECINSTR: u64 = 4;

// Relocation types the runtime object uses (x86-64).
const R_X86_64_PC32: u32 = 2;
const R_X86_64_PLT32: u32 = 4;

fn align_up(x: u64, a: u64) -> u64 {
    (x + a - 1) / a * a
}

// ------------------------- little-endian readers ---------------------------

fn rd_u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn rd_u64(b: &[u8], o: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[o..o + 8]);
    u64::from_le_bytes(a)
}

// --------------------------- relocatable object ----------------------------

/// A parsed relocatable object: the sections we link plus the symbol table and
/// the .text relocations we apply. Everything else (.eh_frame, comments) is
/// ignored -- the runtime throws nothing, so no unwind tables are needed.
struct ObjFile {
    text: Vec<u8>,
    rodata: Vec<u8>,
    data: Vec<u8>,
    bss_size: usize,
    /// (name, section index, value). Section symbols carry an empty name.
    symbols: Vec<(String, u16, u64)>,
    /// (place offset in .text, symbol index, addend, type).
    text_relocs: Vec<(u64, usize, i64, u32)>,
    /// section index -> section name, for base resolution.
    sec_names: std::collections::HashMap<u16, String>,
}

/// Parse an ELF64 relocatable object (as `cc -c` emits). Returns `Err` on any
/// structural surprise so a malformed object fails the emit rather than
/// producing a broken binary.
fn parse_obj(bytes: &[u8]) -> Result<ObjFile, String> {
    if bytes.len() < 64 || &bytes[0..4] != b"\x7fELF" {
        return Err("runtime object is not an ELF file".into());
    }
    if bytes[4] != 2 {
        return Err("runtime object is not ELF64".into());
    }
    let e_shoff = rd_u64(bytes, 0x28) as usize;
    let e_shentsize = rd_u16(bytes, 0x3a) as usize;
    let e_shnum = rd_u16(bytes, 0x3c) as usize;
    let e_shstrndx = rd_u16(bytes, 0x3e) as usize;
    if e_shoff == 0 || e_shnum == 0 {
        return Err("runtime object has no section headers".into());
    }
    // Section header tuple: (name, type, flags, offset, size, link, info, entsize).
    let sh = |i: usize| -> (u32, u32, u64, u64, u64, u32, u32, u64) {
        let o = e_shoff + i * e_shentsize;
        (
            rd_u32(bytes, o),
            rd_u32(bytes, o + 4),
            rd_u64(bytes, o + 8),
            rd_u64(bytes, o + 0x18),
            rd_u64(bytes, o + 0x20),
            rd_u32(bytes, o + 0x28),
            rd_u32(bytes, o + 0x2c),
            rd_u64(bytes, o + 0x30),
        )
    };
    let (_, _, _, str_off, str_size, _, _, _) = sh(e_shstrndx);
    let name_at = |off: u32| -> String {
        let start = str_off as usize + off as usize;
        let mut end = start;
        while end < bytes.len() && bytes[end] != 0 {
            end += 1;
        }
        String::from_utf8_lossy(&bytes[start..end]).into_owned()
    };
    let mut sec_names: std::collections::HashMap<u16, String> = std::collections::HashMap::new();
    let mut by_name: std::collections::HashMap<String, (u32, u32, u64, u64, u64, u32, u32, u64)> =
        std::collections::HashMap::new();
    for i in 0..e_shnum {
        let h = sh(i);
        let nm = name_at(h.0);
        sec_names.insert(i as u16, nm.clone());
        by_name.insert(nm, h);
    }
    let section_bytes = |h: (u32, u32, u64, u64, u64, u32, u32, u64)| -> Vec<u8> {
        if h.1 == SHT_NOBITS {
            Vec::new()
        } else {
            let o = h.3 as usize;
            bytes[o..o + h.4 as usize].to_vec()
        }
    };
    let text = section_bytes(by_name[".text"]);
    let rodata = section_bytes(by_name[".rodata"]);
    let data = section_bytes(by_name[".data"]);
    let bss_size = by_name[".bss"].4 as usize;

    // Symbol table + its string table.
    let sym_link = by_name[".symtab"].5;
    let (_, _, _, symstr_off, symstr_size, _, _, _) = sh(sym_link as usize);
    let sym_name = |name_off: u32| -> String {
        let start = symstr_off as usize + name_off as usize;
        let mut end = start;
        while end < symstr_off as usize + symstr_size as usize && bytes[end] != 0 {
            end += 1;
        }
        String::from_utf8_lossy(&bytes[start..end]).into_owned()
    };
    let (_, _, _, sym_off, sym_size, _, _, _) = by_name[".symtab"];
    let entsize = 24usize; // Elf64_Sym is always 24 bytes
    let mut symbols: Vec<(String, u16, u64)> = Vec::new();
    let mut o = sym_off as usize;
    while o + 24 <= sym_off as usize + sym_size as usize {
        let st_name = rd_u32(bytes, o);
        let st_shndx = rd_u16(bytes, o + 6);
        let st_value = rd_u64(bytes, o + 8);
        symbols.push((sym_name(st_name), st_shndx, st_value));
        o += entsize;
    }

    // .rela.text relocations.
    let mut text_relocs: Vec<(u64, usize, i64, u32)> = Vec::new();
    if let Some(&(_, _, _, rel_off, rel_size, _, _, _)) = by_name.get(".rela.text") {
        let re = 24usize; // Elf64_Rela is always 24 bytes
        let mut o = rel_off as usize;
        while o + 24 <= rel_off as usize + rel_size as usize {
            let r_offset = rd_u64(bytes, o);
            let r_info = rd_u64(bytes, o + 8);
            let r_addend = rd_u64(bytes, o + 16) as i64;
            let r_sym = (r_info >> 32) as usize;
            let r_type = (r_info & 0xffffffff) as u32;
            text_relocs.push((r_offset, r_sym, r_addend, r_type));
            o += re;
        }
    }

    Ok(ObjFile { text, rodata, data, bss_size, symbols, text_relocs, sec_names })
}

/// Compile `runtime.c` to a relocatable object and return its bytes. Cached for
/// the process (the runtime source is fixed), so a test binary that emits many
/// programs runs `cc` once.
static RUNTIME_OBJ: OnceLock<Result<Vec<u8>, String>> = OnceLock::new();
static RUNTIME_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Fixed name of the freestanding translation unit that gives the `jx_rt_*`
/// runtime-helper family a definition inside a standalone image.
///
/// The name is part of the artifact's bytes: `cc` records it as an `STT_FILE`
/// symbol, and a linker that consumes the object carries that string into the
/// image verbatim. A pid- or clock-derived name would put a process-local
/// value into the artifact, so the name is fixed and uniqueness comes from the
/// per-process scratch *directory* instead, which never reaches a symbol
/// table.
pub const RUNTIME_SUPPORT_SHIM_NAME: &str = "jx_rt_support.c";

/// The standalone runtime-helper support TU, embedded rather than checked in
/// so emission needs no second C file on disk and no build-system change.
///
/// It carries two kinds of definition.
///
/// **The `jx_rt_*` family members with no standalone implementation**, as
/// *weak* decliners:
///
///   * `jx_rt_call` — an indirect call. The in-process shim declines every one
///     of these until the C1 callback-return protocol lands
///     (`metal_dispatch`'s helper table), so declining here returns the *same*
///     answer rather than a weaker one. A standalone image has no host process
///     to hand the call to, so there is nothing else it could honestly do.
///   * `jx_rt_pin_root` — a host-only pin. Nothing in a standalone image moves
///     an object (the support runtime's arena is a bump allocator and the
///     collector never runs), so there is no pin to take; no Metal backend
///     emits one either.
///   * `jx_rt_root_shape` — the shape id behind a root handle, which only the
///     host's shape table can answer. No codegen emits one.
///
/// Each returns `JX_RT_FALLBACK`, which is the protocol's *refusal*, not a
/// wrong answer: the generated code's failure exit then runs `jx_trap`, so the
/// image reports a trap and exits 1 instead of jumping to an address nothing
/// defines. That is the same fail-closed outcome the emit-time gate produces,
/// reached one layer lower — and it is why a definition here never turns a
/// refusal into an answer.
///
/// The definitions are **weak** on purpose. `runtime.c` defines none of the
/// family and the Metal artifact's own support TU defines the other eight, so
/// today nothing overrides them; if a real implementation ever lands in
/// either, the strong definition wins and this decliner drops out of the link
/// instead of colliding with it.
///
/// **The libc primitives the Metal lowering's native code references**, as
/// *real* freestanding implementations: `memset`, `memcpy`, `memmove`,
/// `memcmp` and `strlen`. LLVM expresses a zero-fill or a structure copy as a
/// call to one of these rather than an inline loop, so a native unit that
/// zeroes an array imports the name — and a standalone artifact has no libc
/// to resolve it (the emit-time gate refuses an object that imports one,
/// which is why `spectral`'s native unit was declined until these landed).
/// These are implementations rather than decliners because a wrong answer
/// here is a wrong answer in the artifact; each is auditable line by line and
/// is differentially tested against the host libc over every alignment and
/// size in `tests/elf.rs`.
///
/// Freestanding throughout: no libc, no headers, no statics, and no call of
/// their own — so the object imports nothing and links into any image. The
/// `cc` invocations below pass `-fno-builtin` and
/// `-fno-tree-loop-distribute-patterns` for exactly that reason: without
/// them the compiler is free to turn the byte loops back into `memset` /
/// `memcpy` calls, which would make these definitions import the very
/// symbols they define.
pub const RUNTIME_SUPPORT_SHIM_SOURCE: &str = r#"/* JX-IR standalone runtime-helper support TU.
 *
 * Two kinds of definition, both freestanding:
 *
 *   * the `jx_rt_*` family members with no standalone implementation, as
 *     weak decliners — see `backend::elf::RUNTIME_SUPPORT_SHIM_SOURCE` for
 *     why each one refuses, why the refusal is weak, and why refusing is
 *     the honest answer;
 *   * the libc primitives the Metal lowering's native code references, as
 *     real implementations. A native unit that zeroes an array imports
 *     `memset` (LLVM expresses the zero-fill as a call, not a loop), and a
 *     standalone artifact has no libc to resolve it, so the image carries
 *     its own. A wrong answer here is a wrong answer in the artifact, so
 *     each one is written to be auditable line by line and is
 *     differentially tested against the host libc in `tests/elf.rs`.
 *
 * Freestanding: no libc, no headers, no statics, no calls of their own.
 * The `cc` invocations in this module pass `-fno-builtin` and
 * `-fno-tree-loop-distribute-patterns` so the compiler cannot turn the
 * byte loops below back into `memset`/`memcpy` calls — which would make
 * these definitions import the very symbols they define.
 */

#define JX_RT_FALLBACK 1

__attribute__((weak)) long jx_rt_call(const void *block)
{
    (void)block;
    return JX_RT_FALLBACK;
}

__attribute__((weak)) long jx_rt_pin_root(const void *block)
{
    (void)block;
    return JX_RT_FALLBACK;
}

__attribute__((weak)) long jx_rt_root_shape(const void *block)
{
    (void)block;
    return JX_RT_FALLBACK;
}

/* ------------------------------------------------------------------ *
 * The libc primitives, word at a time.
 * ------------------------------------------------------------------ */

typedef __SIZE_TYPE__ jx_size_t;
typedef unsigned long __attribute__((__may_alias__)) jx_word;

#define JX_WORD_BYTES 8
#define JX_WORD_MASK (JX_WORD_BYTES - 1)
#define JX_ONES ((jx_word)0x0101010101010101UL)
#define JX_HIGHS ((jx_word)0x8080808080808080UL)

_Static_assert(sizeof(jx_word) == JX_WORD_BYTES,
               "the word-at-a-time primitives assume a 64-bit long");

/* Copy n bytes forward, a word at a time once both pointers are aligned.
 * `static`: no symbol-table entry and no relocation of its own, so the
 * translation unit stays a self-contained object whatever the linker does
 * with it. Overlapping regions are the caller's problem to detect;
 * `memmove` does that and copies backward instead. */
static void jx_copy_forward(unsigned char *d, const unsigned char *s, jx_size_t n)
{
    while (n > 0 && (((unsigned long)d | (unsigned long)s) & JX_WORD_MASK) != 0) {
        *d++ = *s++;
        n--;
    }
    while (n >= JX_WORD_BYTES) {
        *(jx_word *)d = *(const jx_word *)s;
        d += JX_WORD_BYTES;
        s += JX_WORD_BYTES;
        n -= JX_WORD_BYTES;
    }
    while (n > 0) {
        *d++ = *s++;
        n--;
    }
}

void *memset(void *dest, int c, jx_size_t n)
{
    unsigned char *d = (unsigned char *)dest;
    unsigned char v = (unsigned char)c;
    jx_word word = JX_ONES * (jx_word)v;

    while (n > 0 && ((unsigned long)d & JX_WORD_MASK) != 0) {
        *d++ = v;
        n--;
    }
    while (n >= JX_WORD_BYTES) {
        *(jx_word *)d = word;
        d += JX_WORD_BYTES;
        n -= JX_WORD_BYTES;
    }
    while (n > 0) {
        *d++ = v;
        n--;
    }
    return dest;
}

void *memcpy(void *dest, const void *src, jx_size_t n)
{
    jx_copy_forward((unsigned char *)dest, (const unsigned char *)src, n);
    return dest;
}

void *memmove(void *dest, const void *src, jx_size_t n)
{
    unsigned char *d = (unsigned char *)dest;
    const unsigned char *s = (const unsigned char *)src;

    if (d == s || n == 0) {
        return dest;
    }
    if (d < s || d >= s + n) {
        /* No overlap in the copy direction: forward is safe. */
        jx_copy_forward(d, s, n);
        return dest;
    }
    /* Overlapping with the destination above the source: copy from the end
     * so every write lands on a byte no later read touches. */
    d += n;
    s += n;
    while (n > 0 && ((unsigned long)d & JX_WORD_MASK) != 0) {
        *--d = *--s;
        n--;
    }
    while (n >= JX_WORD_BYTES) {
        d -= JX_WORD_BYTES;
        s -= JX_WORD_BYTES;
        *(jx_word *)d = *(const jx_word *)s;
        n -= JX_WORD_BYTES;
    }
    while (n > 0) {
        *--d = *--s;
        n--;
    }
    return dest;
}

int memcmp(const void *a, const void *b, jx_size_t n)
{
    const unsigned char *pa = (const unsigned char *)a;
    const unsigned char *pb = (const unsigned char *)b;

    while (n >= JX_WORD_BYTES) {
        jx_word wa = *(const jx_word *)pa;
        jx_word wb = *(const jx_word *)pb;
        if (wa != wb) {
            break;
        }
        pa += JX_WORD_BYTES;
        pb += JX_WORD_BYTES;
        n -= JX_WORD_BYTES;
    }
    while (n > 0) {
        if (*pa != *pb) {
            return (int)*pa - (int)*pb;
        }
        pa++;
        pb++;
        n--;
    }
    return 0;
}

jx_size_t strlen(const char *s)
{
    const unsigned char *p = (const unsigned char *)s;

    while (((unsigned long)p & JX_WORD_MASK) != 0) {
        if (*p == 0) {
            return (jx_size_t)(p - (const unsigned char *)s);
        }
        p++;
    }
    for (;;) {
        jx_word w = *(const jx_word *)p;
        /* Nonzero exactly when some byte of `w` is zero; on this
         * little-endian target the lowest set bit belongs to the
         * lowest-addressed zero byte, so its byte index is the
         * trailing-zero count divided by eight. */
        jx_word t = (w - JX_ONES) & ~w & JX_HIGHS;
        if (t != 0) {
            return (jx_size_t)(p - (const unsigned char *)s)
                + (jx_size_t)(__builtin_ctzl(t) >> 3);
        }
        p += JX_WORD_BYTES;
    }
}

/* ------------------------------------------------------------------ *
 * The SPP parallel-loop helper.
 * ------------------------------------------------------------------ */

/* The shape of an out-of-line body the backend synthesises for a loop the SPP
 * bridge certified `Doall`: entered once per chunk with the chunk's bounds in
 * `rdi`/`rsi` and the loop-invariant parameter block in `rdx`. */
typedef long (*jx_parallel_body)(long chunk_lo, long chunk_hi, const void *param);

/* The host-side helper `backend::x86_64::jxrt_parallel_for` implements by
 * splitting the iteration space across threads. A standalone artifact has no
 * thread pool of its own, so this is the *serial* arm: the body runs once over
 * the whole range.
 *
 * That is not an approximation. A `Doall` verdict is the statement that the
 * iterations do not interfere, so the union of the chunks' effects is the whole
 * loop executed in some order — and the host helper itself runs exactly this
 * arm below its spawn threshold (`JX_SPP_SERIAL_TRIPS`, 65536 by default),
 * because below it the spawn/join cost dominates. The split is a performance
 * choice, never a soundness one, and the caller discards the return value: it
 * reads the loop's exit values back out of the parameter block, not out of
 * `rax`. What the artifact gives up is the multi-core speedup on a loop whose
 * trip count clears the threshold, which is a measurement to report rather
 * than a correctness question.
 *
 * `step` is accepted and ignored, exactly as the host serial arm ignores it:
 * the body walks its own range.
 */
long jxrt_parallel_for(const void *body, long lo, long hi, long step,
                       const void *param, long threads)
{
    (void)step;
    (void)threads;
    if (body == 0 || hi <= lo || step <= 0) {
        return 0;
    }
    return ((jx_parallel_body)body)(lo, hi, param);
}
"#;

/// The compiled support TU, once per process.
static SUPPORT_OBJ: OnceLock<Result<Vec<u8>, String>> = OnceLock::new();

/// The standalone runtime-helper support object, compiled once per process.
///
/// Two consumers need the same bytes: the `-o` path merges it into the
/// runtime object (see [`compile_runtime`]), and the Metal artifact path
/// links it into the deployed image (`bin/jx/emit_artifact.rs`). Both take it
/// from here so there is exactly one definition of the family.
pub fn runtime_support_shim_object() -> Result<&'static [u8], String> {
    SUPPORT_OBJ
        .get_or_init(compile_support_shim)
        .as_ref()
        .map(|v| v.as_slice())
        .map_err(|e| e.clone())
}

/// Compile [`RUNTIME_SUPPORT_SHIM_SOURCE`] into a relocatable object.
///
/// The source is written under its fixed name inside a per-process scratch
/// directory and `cc` runs there with the name spelled relatively, so the
/// `STT_FILE` symbol the compiler records is exactly
/// [`RUNTIME_SUPPORT_SHIM_NAME`] and the object's bytes do not depend on
/// which process — or which scratch directory — built them.
fn compile_support_shim() -> Result<Vec<u8>, String> {
    let dir = std::env::temp_dir().join(format!("jx_rt_support_{}", std::process::id()));
    if let Err(e) = std::fs::create_dir_all(&dir) {
        return Err(format!("cannot create the support TU scratch directory: {}", e));
    }
    let src = dir.join(RUNTIME_SUPPORT_SHIM_NAME);
    if let Err(e) = std::fs::write(&src, RUNTIME_SUPPORT_SHIM_SOURCE) {
        let _ = std::fs::remove_dir_all(&dir);
        return Err(format!("cannot write the runtime-helper support TU: {}", e));
    }
    let obj = dir.join("jx_rt_support.o");
    // `-fno-builtin` and `-fno-tree-loop-distribute-patterns`: the support TU
    // *defines* `memset`/`memcpy`/… with explicit byte loops, and without
    // these the compiler is free to recognize the loops and emit calls to
    // the very symbols being defined — an object that imports what it
    // defines, which the standalone gates refuse. `-fno-stack-protector`
    // keeps `__stack_chk_fail` out for the same reason.
    let out = std::process::Command::new("cc")
        .args([
            "-ffreestanding",
            "-fno-stack-protector",
            "-fno-builtin",
            "-fno-tree-loop-distribute-patterns",
            "-nostdlib",
            "-fPIC",
            "-fvisibility=hidden",
            "-c",
            RUNTIME_SUPPORT_SHIM_NAME,
            "-o",
            "jx_rt_support.o",
        ])
        .current_dir(&dir)
        .output()
        .map_err(|e| format!("failed to run cc: {}", e))?;
    if !out.status.success() {
        let _ = std::fs::remove_dir_all(&dir);
        return Err(format!(
            "cc failed on {}: {}",
            RUNTIME_SUPPORT_SHIM_NAME,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let bytes = std::fs::read(&obj).map_err(|e| format!("cannot read the support object: {}", e));
    let _ = std::fs::remove_dir_all(&dir);
    bytes
}

fn runtime_obj_bytes() -> Result<&'static [u8], String> {
    RUNTIME_OBJ
        .get_or_init(|| compile_runtime())
        .as_ref()
        .map(|v| v.as_slice())
        .map_err(|e| e.clone())
}

/// Compile `runtime.c` and the runtime-helper support TU into **one**
/// relocatable object.
///
/// `cc -r` performs a partial link: it concatenates the two translation
/// units' sections and unions their symbol tables, resolving references
/// between them. Doing the merge there rather than in the mini-linker below
/// keeps `emit_elf` linking a single object, and it puts the support TU's
/// definitions in the image next to `runtime.c`'s — which is what makes the
/// `jx_rt_*` family rewritable in a standalone `-o` binary.
///
/// Both inputs are named with fixed names inside a per-process scratch
/// directory: the machine is shared and cargo test runs emits on parallel
/// threads, but a pid- or clock-derived *name* would reach the object's
/// `STT_FILE` symbol and from there the artifact's bytes.
fn compile_runtime() -> Result<Vec<u8>, String> {
    let src = concat!(env!("CARGO_MANIFEST_DIR"), "/src/backend/runtime.c");
    if !std::path::Path::new(src).exists() {
        return Err(format!("runtime source not found: {}", src));
    }
    let dir = std::env::temp_dir().join(format!(
        "jx_runtime_{}_{}",
        std::process::id(),
        RUNTIME_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    if let Err(e) = std::fs::create_dir_all(&dir) {
        return Err(format!("cannot create the runtime scratch directory: {}", e));
    }
    let shim = dir.join(RUNTIME_SUPPORT_SHIM_NAME);
    if let Err(e) = std::fs::write(&shim, RUNTIME_SUPPORT_SHIM_SOURCE) {
        let _ = std::fs::remove_dir_all(&dir);
        return Err(format!("cannot write the runtime-helper support TU: {}", e));
    }
    let obj = dir.join("jx_runtime.o");
    // The same freestanding flag set `compile_support_shim` uses, and for the
    // same reason: the support TU defines `memset`/`memcpy`/… with explicit
    // byte loops, and the compiler must not be free to turn those loops back
    // into calls to the symbols being defined.
    let out = std::process::Command::new("cc")
        .args([
            "-ffreestanding",
            "-fno-stack-protector",
            "-fno-builtin",
            "-fno-tree-loop-distribute-patterns",
            "-nostdlib",
            "-fPIC",
            "-fvisibility=hidden",
            "-r",
            src,
            RUNTIME_SUPPORT_SHIM_NAME,
            "-o",
            "jx_runtime.o",
        ])
        .current_dir(&dir)
        .output()
        .map_err(|e| format!("failed to run cc: {}", e))?;
    if !out.status.success() {
        let _ = std::fs::remove_dir_all(&dir);
        return Err(format!(
            "cc failed on runtime.c + {}: {}",
            RUNTIME_SUPPORT_SHIM_NAME,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let bytes = std::fs::read(&obj).map_err(|e| format!("cannot read runtime object: {}", e));
    let _ = std::fs::remove_dir_all(&dir);
    bytes
}

/// The addresses the backend baked into the JS code, paired with the runtime
/// symbol each must be rewritten to. Every entry is either an `extern
/// "sysv64"` helper function or a static whose *address* generated code
/// dereferences:
///   * the seven `print` helpers and `jx_trap_report` (trap stubs),
///   * `jx_trap` (the Metal backends' trap site: report + clean exit, which
///     `runtime.c` defines next to `jx_trap_report`),
///   * `JX_STACK_LIMIT` (recursion-guard static, prologue dereferences it),
///   * `JX_GC_POLL_FLAG` + `jx_gc_safepoint_poll` (the GC safepoint poll the
///     prologue / loop back edges / allocation sites emit),
///   * `jx_proto_mutate` (the prototype-write hook every field store calls),
///   * the string helpers and `jx_eval_compile` (host-helper `FuncAddr`s the
///     driver lets through when they are materialised but never called),
///   * and the three `jx_rt_*` family members with no standalone
///     implementation (`jx_rt_call`, `jx_rt_pin_root`, `jx_rt_root_shape`),
///     whose host addresses are the in-process dispatcher shims',
///   * and `jxrt_parallel_for`, the SPP helper a certified-`Doall` loop calls
///     in place of its own blocks, whose host address is a Rust function in
///     `x86_64` that the support TU mirrors for the image.
///
/// Each name must be *defined* by the merged runtime object — `runtime.c`'s
/// own symbols plus the support TU's — and entries it does not define are
/// skipped (the driver rejects programs that *call* those helpers, so their
/// baked addresses are never executed). The three `jx_rt_*` entries are
/// defined, by the support TU: an image that baked one of their host
/// addresses is rewritten to a decliner that refuses and traps, never to an
/// address nothing defines.
fn extern_symbols() -> Vec<(&'static str, usize)> {
    use crate::backend::x86_64::{
        jx_eval_compile, jx_gc_safepoint_poll, jx_now, jx_print_bool, jx_print_f64, jx_print_func,
        jx_print_func_or_int, jx_print_i64, jx_print_obj, jx_print_str, jx_str_charat, jx_str_cmp,
        jx_str_concat, jx_str_eq, jx_str_length, jx_trap_report, JX_GC_POLL_FLAG, JX_STACK_LIMIT,
    };
    // The Metal trap site is a Rust shim in the dispatcher rather than an
    // `x86_64` helper, so its host address comes from there. A standalone
    // image that baked it is rewritten to `runtime.c`'s `jx_trap`, exactly as
    // every other entry here is. The three `jx_rt_*` decliners are the same
    // story one step further out: their host addresses are the dispatcher's
    // in-process shims, and the support TU supplies the standalone half.
    use crate::backend::metal_dispatch::{jx_rt_call, jx_rt_pin_root, jx_rt_root_shape, jx_trap};
    // The libc primitives the Metal lowering's native code references. The
    // host process is a normal Rust binary, so libc is linked and these
    // addresses resolve; the support TU (`RUNTIME_SUPPORT_SHIM_SOURCE`)
    // defines the standalone half, so an image that baked one of them is
    // rewritten to that definition rather than left pointing into the build
    // machine. The x86-64 backend bakes none of them today — the reference
    // comes from the Metal path's LLVM codegen — so these entries are the
    // rewrite table's forward half, kept complete for the day a backend
    // emits one.
    extern "C" {
        fn memset(dest: *mut std::ffi::c_void, c: i32, n: usize) -> *mut std::ffi::c_void;
        fn memcpy(
            dest: *mut std::ffi::c_void,
            src: *const std::ffi::c_void,
            n: usize,
        ) -> *mut std::ffi::c_void;
        fn memmove(
            dest: *mut std::ffi::c_void,
            src: *const std::ffi::c_void,
            n: usize,
        ) -> *mut std::ffi::c_void;
        fn memcmp(a: *const std::ffi::c_void, b: *const std::ffi::c_void, n: usize) -> i32;
        fn strlen(s: *const std::ffi::c_char) -> usize;
    }
    vec![
        ("jx_print_i64", jx_print_i64 as *const () as usize),
        ("jx_print_f64", jx_print_f64 as *const () as usize),
        ("jx_print_str", jx_print_str as *const () as usize),
        // A proven-Bool `print` goes through the lowering's `FID_PRINT_BOOL`
        // helper (a bool and the integer 1 are the same machine word, so the
        // integer printer would show `1`). Without this entry the ELF writer
        // left the baked host address in place and the driver refused the whole
        // program — with a message that blamed a runtime `eval` the program did
        // not contain.
        ("jx_print_bool", jx_print_bool as *const () as usize),
        ("jx_print_obj", jx_print_obj as *const () as usize),
        ("jx_print_func", jx_print_func as *const () as usize),
        ("jx_print_func_or_int", jx_print_func_or_int as *const () as usize),
        ("jx_trap_report", jx_trap_report as *const () as usize),
        ("jx_trap", jx_trap as *const () as usize),
        ("JX_STACK_LIMIT", &JX_STACK_LIMIT as *const _ as usize),
        ("JX_GC_POLL_FLAG", &JX_GC_POLL_FLAG as *const _ as usize),
        ("jx_gc_safepoint_poll", jx_gc_safepoint_poll as *const () as usize),
        (
            "jx_proto_mutate",
            crate::dynamic::proto_invalid::jx_proto_mutate as *const () as usize,
        ),
        ("jx_str_concat", jx_str_concat as *const () as usize),
        ("jx_str_charat", jx_str_charat as *const () as usize),
        ("jx_str_eq", jx_str_eq as *const () as usize),
        ("jx_str_cmp", jx_str_cmp as *const () as usize),
        ("jx_str_length", jx_str_length as *const () as usize),
        // The host clock (`Date.now()`): `runtime.c` defines the standalone
        // half as the raw `clock_gettime` syscall, so an image that baked the
        // in-process address is rewritten to it rather than left pointing into
        // the build machine.
        ("jx_now", jx_now as *const () as usize),
        ("jx_eval_compile", jx_eval_compile as *const () as usize),
        // The SPP parallel-loop helper. A certified-`Doall` loop is replaced by
        // a call to it, so every program the bridge acts on bakes its host
        // address; the support TU defines the standalone half (the serial arm,
        // which is what the host helper itself runs below its spawn
        // threshold).
        (
            "jxrt_parallel_for",
            crate::backend::x86_64::jxrt_parallel_for as *const () as usize,
        ),
        // The `jx_rt_*` family members with no standalone implementation.
        // The support TU defines each of these, so an image that baked the
        // dispatcher's address for one is rewritten to a decliner that
        // refuses (and therefore traps) rather than to nothing.
        ("jx_rt_call", jx_rt_call as *const () as usize),
        ("jx_rt_pin_root", jx_rt_pin_root as *const () as usize),
        ("jx_rt_root_shape", jx_rt_root_shape as *const () as usize),
        // The libc primitives, defined by the support TU as real
        // implementations (see `RUNTIME_SUPPORT_SHIM_SOURCE`).
        ("memset", memset as *const () as usize),
        ("memcpy", memcpy as *const () as usize),
        ("memmove", memmove as *const () as usize),
        ("memcmp", memcmp as *const () as usize),
        ("strlen", strlen as *const () as usize),
    ]
}

/// The runtime symbol a host helper `FId` (`backend::x86_64`'s
/// `HOST_HELPER_FID_BASE` family) resolves to inside an emitted image, or `None`
/// when the freestanding runtime has no implementation for it.
///
/// This is the ELF writer's own answer to "can a standalone image call this?",
/// and the driver must ask it rather than assuming: a helper the writer
/// relocates is a helper `runtime.c` defines (the two tables are kept in step
/// here, in one place), so a program that calls one is emittable. A helper this
/// answers `None` for cannot be reached in an image at all — the baked address
/// would be a jump into the driver process's address space — so the driver
/// refuses the program, *naming the helper and the language feature it serves*
/// (`host_helper_feature`).
///
/// Historically the driver refused every host helper whatsoever, including the
/// five string helpers and the seven print helpers that `elf::extern_symbols`
/// relocates and `runtime.c` implements: `var a="a"; print(a+"b");` was turned
/// away with a message about runtime `eval`. That is the bug this function
/// exists to close.
pub fn relocated_host_helper(fid: u32) -> Option<&'static str> {
    use crate::backend::x86_64 as x;
    Some(match fid {
        x::FID_STR_CONCAT => "jx_str_concat",
        x::FID_STR_CHARAT => "jx_str_charat",
        x::FID_STR_EQ => "jx_str_eq",
        x::FID_STR_CMP => "jx_str_cmp",
        x::FID_STR_LENGTH => "jx_str_length",
        x::FID_PRINT_BOOL => "jx_print_bool",
        x::FID_NOW => "jx_now",
        // A runtime `eval` is *relocatable* — `runtime.c` defines a twin — but
        // the twin is a decliner, because the thing being relocated is the whole
        // T0 compiler. It is reported as unemittable for that reason, by
        // `host_helper_feature`, which is the honest answer.
        _ => return None,
    })
}

/// What a host helper `FId` implements, as `(helper symbol, language feature)`,
/// for the refusal message. Every FID in `backend::x86_64`'s reserved range is
/// named here so a user is told *which* helper their program reached and *which
/// construct* pulled it in — never a guess, and never a feature the program does
/// not contain.
pub fn host_helper_feature(fid: u32) -> (&'static str, &'static str) {
    use crate::backend::x86_64 as x;
    match fid {
        x::FID_STR_CONCAT => ("jx_str_concat", "string concatenation"),
        x::FID_STR_CHARAT => ("jx_str_charat", "string indexing (`s[i]`)"),
        x::FID_STR_EQ => ("jx_str_eq", "string equality"),
        x::FID_STR_CMP => ("jx_str_cmp", "string ordering"),
        x::FID_STR_LENGTH => ("jx_str_length", "`s.length`"),
        x::FID_MAP_NEW => ("jx_map_new", "`new Map()`"),
        x::FID_SET_NEW => ("jx_set_new", "`new Set()`"),
        x::FID_MAP_SET => ("jx_map_set", "`Map.prototype.set`"),
        x::FID_MAP_GET => ("jx_map_get", "`Map.prototype.get`"),
        x::FID_MAP_HAS => ("jx_map_has", "`Map.prototype.has`"),
        x::FID_MAP_DELETE => ("jx_map_delete", "`Map.prototype.delete`"),
        x::FID_MAP_CLEAR => ("jx_map_clear", "`Map.prototype.clear`"),
        x::FID_MAP_SIZE => ("jx_map_size", "`Map.prototype.size`"),
        x::FID_SET_ADD => ("jx_set_add", "`Set.prototype.add`"),
        x::FID_MAP_KEY_AT => ("jx_map_key_at", "iterating a `Map`'s keys"),
        x::FID_MAP_VAL_AT => ("jx_map_val_at", "iterating a `Map`'s values"),
        x::FID_MAP_LIVE_AT => ("jx_map_live_at", "iterating a `Map`"),
        x::FID_MAP_PRINT => ("jx_map_print", "printing a `Map`"),
        x::FID_SET_PRINT => ("jx_set_print", "printing a `Set`"),
        x::FID_PRINT_BOOL => ("jx_print_bool", "printing a boolean value"),
        x::FID_MAP_PRINTVAL => ("jx_print_mapval", "printing a `Map` value"),
        x::FID_MAP_PRINTVAL_KEY => ("jx_print_mapval_key", "printing a `Map` lookup"),
        x::FID_EVAL_COMPILE => ("jx_eval_compile", "runtime `eval`"),
        x::FID_OBJ_KEY_COUNT => ("jx_obj_key_count", "`for…in` over a union-shaped object"),
        x::FID_OBJ_KEY_AT => ("jx_obj_key_at", "`for…in` over a union-shaped object"),
        x::FID_NOW => ("jx_now", "`Date.now()`"),
        _ => ("<unrecognised host helper>", "an unknown runtime helper"),
    }
}

/// The driver-published tables the standalone runtime needs to reproduce the
/// in-memory object/array/function `print` formatting. `shape_names` is indexed
/// by shape id; `func_names` by `fid - 1` (parallel to the emitted functions).
/// Both are serialized into the binary's .rodata and walked by offset at run
/// time (see `runtime.c`'s print-table section).
///
/// `shape_ctors` is parallel to `shape_names` and carries each shape's
/// class-instance prefix (`Point { x: 1 }`), empty when the shape is not a
/// named class instance — the same `Option<String>` the in-memory
/// `JxPrintShape::ctor` holds, flattened to `""` because the offset-walked
/// format has no tag to spend.
///
/// The per-shape **field-kind block** and the `extends` link are not fields
/// here: `emit_elf` asks `backend::x86_64` for them at serialisation time
/// (`shape_field_kind_code` / `shape_parent_shape`), so the image is built from
/// the same per-shape table the in-process renderer reads — there is no second
/// copy to keep in step and no new input the driver has to supply.
pub struct PrintTables {
    pub shape_names: Vec<Vec<String>>,
    pub shape_ctors: Vec<String>,
    pub func_names: Vec<String>,
}

/// The bump heap `backend::x86_64` reserves at the end of every body that
/// allocates: 8 bytes of bump pointer, then this many bytes of arena. Must match
/// `x86_64::HEAP_SIZE` (and `runtime.c`'s `JX_DYN_HEAP_SIZE`); a body's pool
/// length is `pool data + 8 + HEAP_SIZE` exactly, which is how the emitter
/// recovers where the arena starts.
const HEAP_SIZE: u64 = 16 * 1024 * 1024;

/// First word of the body table `emit_elf` writes at the end of the data
/// segment: `[u32 magic][u32 n]` then one `[u64 pool_lo][u64 pool_hi][u64
/// heap_start]` per emitted function. `"BODY"` read as bytes.
pub const BODY_TABLE_MAGIC: u32 = 0x5944_4F42;
const BODY_TABLE_HEADER: u64 = 8;
const BODY_TABLE_ENTRY: u64 = 24;

// ------------------------- SPP out-of-line bodies ---------------------------
//
// A loop the SPP bridge certifies `Doall` is not emitted as itself: the backend
// synthesises (or vectorizes) an *out-of-line body* holding the loop's blocks,
// leaks it into a writable+executable mapping of its own, and replaces the
// loop with a call to `jxrt_parallel_for` that hands that body the iteration
// range. The body is not one of the `CompiledCode`s the driver passes to
// [`emit_elf`], so a standalone `-o` image used to have to refuse the program
// outright: the caller's code baked in two host-process addresses — the body's
// entry and the helper's — and neither existed in the binary.
//
// Both are recoverable here, and that is what this section does:
//
//   * the caller's code is scanned for the helper's baked address, and the body
//     entry is the immediate of the `movabs rdi, imm64` that precedes it;
//   * the body's bytes are read back out of the mapping the backend leaked them
//     into, bounded by the next mapping this process owns so a neighbouring
//     body's bytes can never be mistaken for part of this one;
//   * the image is emitted as a `.jx.spp` section inside the executable text
//     segment — code and constant pool together, because every pool reference
//     is rip-relative and the two are contiguous in the original buffer — and
//     the baked addresses in it are rewritten to what they resolve to in the
//     image, exactly as the runtime helpers' are.
//
// Nothing here weakens a check: a body that cannot be recovered exactly, or
// that references something the image does not define, is refused.

/// One out-of-line body the emitted code calls through `jxrt_parallel_for`.
struct SppBody {
    /// The host-process address the caller baked into its `movabs rdi, imm64`.
    host: u64,
    /// The body's machine code followed by its constant pool.
    image: Vec<u8>,
}

/// The host-process address of the `jxrt_parallel_for` helper.
fn parallel_helper_host() -> u64 {
    crate::backend::x86_64::jxrt_parallel_for as *const () as u64
}

/// One record of this process's memory map: the half-open range `[start, end)`
/// and its permission string, e.g. `"rwxp"`.
struct Vma {
    start: u64,
    end: u64,
    perms: String,
}

/// Read `/proc/self/maps`. An empty list when `/proc` is not mounted, which
/// makes every range query below answer "unknown" rather than guess.
fn read_vmas() -> Vec<Vma> {
    let text = match std::fs::read_to_string("/proc/self/maps") {
        Ok(t) => t,
        Err(_) => return Vec::new(),
    };
    let mut out = Vec::new();
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let (Some(range), Some(perms)) = (fields.next(), fields.next()) else {
            continue;
        };
        let Some((s, e)) = range.split_once('-') else {
            continue;
        };
        let (Ok(start), Ok(end)) = (
            u64::from_str_radix(s, 16),
            u64::from_str_radix(e, 16),
        ) else {
            continue;
        };
        out.push(Vma {
            start,
            end,
            perms: perms.to_string(),
        });
    }
    out
}

/// Is `addr` inside a mapping this process can read, write and execute?
///
/// Every `CompiledCode` the backend produces lives in one: `make_executable`
/// maps it `PROT_READ|PROT_WRITE|PROT_EXEC`. Requiring all three is what keeps a
/// mis-decoded immediate from being read as a body — a pointer into the build
/// machine's read-only text, or into the heap, is not one.
fn in_rwx_vma(addr: u64, vmas: &[Vma]) -> bool {
    vmas.iter()
        .any(|v| addr >= v.start && addr < v.end && v.perms.starts_with("rw") && v.perms.contains('x'))
}

/// Is `addr` inside any executable mapping of this process?
///
/// Wider than [`in_rwx_vma`] on purpose: an address generated code baked in may
/// name the build machine's own read-only text (a Rust helper such as
/// `jx_trap_report`), which is executable but not writable.
fn in_exec_vma(addr: u64, vmas: &[Vma]) -> bool {
    vmas.iter()
        .any(|v| addr >= v.start && addr < v.end && v.perms.contains('x'))
}

/// The body entry address baked into the `movabs rdi, imm64` that precedes the
/// `jxrt_parallel_for` immediate at `helper_off`.
///
/// `emit_parallel_call` builds the six sysv64 arguments in order — `rdi` takes
/// the body first — then loads the helper into `rax` and calls it indirectly,
/// so the body's immediate is the nearest preceding one that names a
/// writable+executable mapping. The mapping test is what makes the search
/// exact: the other immediates in the sequence (`lo`, `hi`, `step`, the thread
/// count) are small integers no mapping covers, and a `movabs` carrying a
/// *function* entry address is excluded by the caller's own check.
///
/// Only the `48 BF` spelling is accepted — `mov_ri` reaches for the `imm32`
/// form whenever the value fits a signed 32-bit integer, and a mapping address
/// never does — so a register other than `rdi`, or a value that is not an
/// address at all, is not mistaken for the body.
fn body_entry_before(code: &[u8], helper_off: usize, vmas: &[Vma]) -> Option<u64> {
    /// How far back from the helper's immediate to look. The argument setup
    /// that separates the two is a few dozen bytes; the margin covers a plan
    /// whose runtime guard emits several clause tests.
    const WINDOW: usize = 512;
    let lo = helper_off.saturating_sub(WINDOW);
    let mut best: Option<u64> = None;
    let mut p = lo;
    while p + 2 <= helper_off {
        if code[p] == 0x48 && code[p + 1] == 0xBF && p + 10 <= code.len() {
            let v = u64::from_le_bytes(code[p + 2..p + 10].try_into().ok()?);
            if p + 10 <= helper_off && in_rwx_vma(v, vmas) {
                best = Some(v);
            }
        }
        p += 1;
    }
    best
}

/// Recover one out-of-line body's machine code and constant pool.
///
/// `hi` is where the body's own mapping ends — the start of the next mapping
/// this process owns, or the end of the containing VMA when the body is the
/// highest one. Reading no further is what keeps a neighbouring body's bytes
/// out of this one's image.
///
/// The image is `[code][pad][constant pool]`: the encoder appends the pool to
/// the same buffer, and every pool reference is rip-relative, so emitting the
/// two contiguously leaves them resolved with no relocation of their own. What
/// has to be worked out is where the image stops, because the mapping is
/// page-rounded and zero-filled past the end. Two observations bracket it: the
/// last non-zero byte, and the furthest rip-relative target (a pool constant
/// whose own bytes are all zero would otherwise be trimmed off the end). The
/// larger of the two, rounded up, is the length.
///
/// A body that allocates carries a 16 MiB bump heap after its pool, which has
/// to be *writable* — and this section is emitted into the read-only+executable
/// text segment, so such a body cannot be carried and is refused. The tell is
/// unambiguous: a run of zeros that starts a fresh page and runs to the end of
/// the body's own mapping. Without a heap the zero fill past the image is
/// shorter than a page, and the next mapping begins with code.
fn read_body_image(host: u64, hi: u64, vmas: &[Vma]) -> Result<Vec<u8>, String> {
    /// A body larger than this is not a body this path can carry. The largest
    /// seen in the wild is a whole-nest clone in the tens of megabytes; the
    /// bound exists so a mis-decoded address cannot ask for an unbounded read.
    const CAP: u64 = 64 << 20;
    let vma = vmas
        .iter()
        .find(|v| host >= v.start && host < v.end && v.perms.starts_with("rw") && v.perms.contains('x'))
        .ok_or_else(|| {
            format!(
                "an SPP out-of-line body at {:#x} is not in a writable+executable mapping of this process",
                host
            )
        })?;
    let end = hi.min(vma.end);
    if end <= host {
        return Err(format!(
            "the SPP out-of-line body at {:#x} has an empty mapping",
            host
        ));
    }
    let len = (end - host).min(CAP) as usize;
    // SAFETY: `[host, end)` lies inside one mapped, readable VMA — `vma` covers
    // `host` and `end <= vma.end` — and the length is capped.
    let buf = unsafe { std::slice::from_raw_parts(host as *const u8, len) };
    if len as u64 == CAP && end - host > CAP {
        return Err(format!(
            "the SPP out-of-line body at {:#x} is larger than {} bytes",
            host, CAP
        ));
    }
    let page = PAGE as usize;
    // A fresh page of zeros that runs to the end of the body's own mapping is
    // the bump heap, not the image's tail.
    let zero_page = (0..len.saturating_sub(page)).find(|&z| buf[z..z + page].iter().all(|&b| b == 0));
    if let Some(z) = zero_page {
        if buf[z..].iter().all(|&b| b == 0) {
            return Err(format!(
                "an SPP out-of-line body at {:#x} carries a bump heap, which a standalone \
                 `-o` build cannot place in its read-only text segment",
                host
            ));
        }
    }
    let last_nz = buf.iter().rposition(|&b| b != 0);
    let mut rip_end = 0usize;
    if let Some(l) = last_nz {
        // Every 4-byte field that could be a rip-relative displacement, and the
        // end of the pool constant it would name. Over-approximating is safe
        // here: it can only make the image longer, never shorter — and a
        // constant whose own bytes are all zero would otherwise be trimmed off
        // the end of the pool.
        //
        // The ModRM test is what keeps the approximation tight. A memory
        // operand addressed relative to `rip` is the one ModRM form with
        // `mod = 00` and `r/m = 101`, so the byte before the displacement is
        // `& 0xC7 == 0x05` — for the legacy encoding and for VEX alike. Every
        // other 4-byte field in the buffer is data, not a displacement.
        for i in 1..l.saturating_sub(3) {
            if buf[i - 1] & 0xC7 != 0x05 {
                continue;
            }
            let d = i32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]);
            let t = i as i64 + 4 + d as i64;
            if t >= 0 && (t as usize) < len {
                rip_end = rip_end.max(t as usize + 8);
            }
        }
    }
    let end = last_nz
        .map_or(0, |l| l + 1)
        .max(rip_end)
        .next_multiple_of(16)
        .min(len);
    if end == 0 {
        return Err(format!("the SPP out-of-line body at {:#x} is empty", host));
    }
    Ok(buf[..end].to_vec())
}

/// Rewrite the host addresses baked into one out-of-line body to the addresses
/// they have in the emitted image.
///
/// The backend bakes an absolute address as the immediate of a `movabs`
/// (`48|49 B8+rd <imm64>`), which is the only form it uses for a value that does
/// not fit a signed 32-bit integer — and every host address is one. Scanning
/// for that shape rather than for the bare 8-byte value is what keeps a pool
/// constant that happens to look like an address from being rewritten, or from
/// being mistaken for an unresolvable reference.
///
/// A baked address the image does not define is a refusal, not a silent leave:
/// the body would jump into the build machine's address space, which is the
/// exact class of bug the standalone path exists to prevent.
fn rewrite_body_image(
    image: &mut [u8],
    ext: &[(u64, u64)],
    ranges: &[(u64, u64, u64)],
    exec: &[Vma],
) -> Result<(), String> {
    let resolve = |v: u64| -> Option<u64> {
        if let Some((_, a)) = ext.iter().find(|(h, _)| *h == v) {
            return Some(*a);
        }
        for (lo, hi, base) in ranges {
            if v >= *lo && v < *hi {
                return Some(base + (v - lo));
            }
        }
        None
    };
    let mut i = 0usize;
    while i + 10 <= image.len() {
        if matches!(image[i], 0x48 | 0x49) && matches!(image[i + 1], 0xB8..=0xBF) {
            let off = i + 2;
            let v = u64::from_le_bytes(image[off..off + 8].try_into().ok().unwrap_or([0; 8]));
            if v == 0 {
                return Err(
                    "an SPP out-of-line body carries an unfilled function-address hole, which a \
                     standalone `-o` build cannot resolve"
                        .to_string(),
                );
            }
            match resolve(v) {
                Some(a) => image[off..off + 8].copy_from_slice(&a.to_le_bytes()),
                None if in_exec_vma(v, exec) => {
                    return Err(format!(
                        "an SPP out-of-line body references {:#x}, which the standalone runtime \
                         does not define",
                        v
                    ));
                }
                None => {}
            }
        }
        i += 1;
    }
    Ok(())
}

/// Emit a standalone ELF for `functions` (index 0 is `<main>`).
///
/// `globals_slots` is the number of 8-byte mutable-global slots the program
/// needs (zero-initialised RW memory). `echo_mode` mirrors the in-memory
/// driver: 0 = the program prints for itself; 1 = print `<main>`'s i64 return;
/// 2 = print it as an f64. `tables` carries the shape field names and the
/// function names the runtime's object/function printer reads.
pub fn emit_elf(
    functions: &[CompiledCode],
    globals_slots: usize,
    echo_mode: u8,
    tables: &PrintTables,
) -> Result<Vec<u8>, String> {
    if functions.is_empty() {
        return Err("no functions to emit".into());
    }
    let obj = parse_obj(runtime_obj_bytes()?)?;

    // name -> (section index, value) for the runtime's own symbols.
    let mut sym_by_name: std::collections::HashMap<&str, (u16, u64)> =
        std::collections::HashMap::new();
    for (name, shndx, value) in &obj.symbols {
        if !name.is_empty() {
            sym_by_name.insert(name.as_str(), (*shndx, *value));
        }
    }

    // ---- per-function code/pool split ------------------------------------
    // `code` is [code bytes][pad][constant pool]. The pool carries the writable
    // bump heap, so it goes in the RW data segment; the code goes in the RX
    // text segment. `data_base` is the split; clamp for a pool-less function
    // (into_bytes returns an unpadded buffer when the pool is empty).
    let n = functions.len();
    let split: Vec<usize> = functions.iter().map(|f| f.data_base.min(f.code.len())).collect();
    let code_len: Vec<usize> = functions.iter().map(|f| f.code.len()).collect();
    let pool_len: Vec<usize> = (0..n).map(|i| code_len[i] - split[i]).collect();

    // ---- the SPP out-of-line bodies --------------------------------------
    // A certified-`Doall` loop is replaced by a call to `jxrt_parallel_for`
    // whose two baked host addresses — the helper's and the out-of-line body's
    // entry — are recovered here and carried into the image as a `.jx.spp`
    // section. A program whose bodies cannot be recovered exactly is refused
    // rather than emitted with a jump into the build process.
    let vmas = read_vmas();
    let helper = parallel_helper_host();
    let mut body_hosts: Vec<u64> = Vec::new();
    for (i, f) in functions.iter().enumerate() {
        let end = split[i];
        if end < 8 {
            continue;
        }
        let mut x = 0usize;
        while x + 8 <= end {
            if rd_u64(&f.code, x) == helper {
                let host = body_entry_before(&f.code, x, &vmas).ok_or_else(|| {
                    "a parallel (SPP-certified Doall) loop is not supported in a standalone `-o` \
                     build: its out-of-line body could not be identified in the emitted code"
                        .to_string()
                })?;
                if functions
                    .iter()
                    .any(|g| !g.code_ptr.is_null() && g.code_ptr as u64 == host)
                {
                    return Err(
                        "a parallel (SPP-certified Doall) loop is not supported in a standalone \
                         `-o` build: the address baked for its out-of-line body names an emitted \
                         function rather than a body"
                            .to_string(),
                    );
                }
                if !body_hosts.contains(&host) {
                    body_hosts.push(host);
                }
            }
            x += 1;
        }
    }
    // Every writable+executable mapping this process owns starts at one of
    // these: an emitted function's own mapping, or an out-of-line body's. The
    // nearest one above a body is where that body's mapping ends, which is what
    // bounds the read of its bytes. A `CompiledCode` whose mapper fell back to
    // a leaked box is not a mapping start, so it is filtered out rather than
    // allowed to bound a read.
    let mut mapping_starts: Vec<u64> = body_hosts.clone();
    for f in functions {
        let p = f.code_ptr as u64;
        if p != 0 && in_rwx_vma(p, &vmas) {
            mapping_starts.push(p);
        }
    }
    let mut bodies: Vec<SppBody> = Vec::with_capacity(body_hosts.len());
    for host in &body_hosts {
        let hi = mapping_starts
            .iter()
            .copied()
            .filter(|s| *s > *host)
            .min()
            .or_else(|| {
                vmas.iter()
                    .find(|v| *host >= v.start && *host < v.end)
                    .map(|v| v.end)
            })
            .ok_or_else(|| format!("the SPP out-of-line body at {:#x} owns no mapping", host))?;
        bodies.push(SppBody {
            host: *host,
            image: read_body_image(*host, hi, &vmas)?,
        });
    }
    // ---- place the bodies inside the executable text segment -------------
    // After the last JS function's code. A body's constant pool is only ever
    // read, so the whole image — code and pool together — is read-only and
    // executable, and no writable+executable region is introduced anywhere in
    // the artifact.
    let phnum: u64 = 4;
    let headers: u64 = 64 + phnum * 56;
    let spp_base = align_up(
        BASE + headers + obj.text.len() as u64 + (0..n).map(|i| split[i] as u64).sum::<u64>(),
        16,
    );
    let mut spp_addr: Vec<u64> = Vec::with_capacity(bodies.len());
    let mut acc = spp_base;
    for b in &bodies {
        acc = align_up(acc, 16);
        spp_addr.push(acc);
        acc += b.image.len() as u64;
    }
    let spp_total = acc - spp_base;

    let globals_len = globals_slots.max(1) * 8;

    // ---- sizes and file offsets -------------------------------------------
    // The bodies start 16-aligned, so the gap between the last function's code
    // and the first body is part of the text content.
    let text_content = (spp_base - BASE - headers) + spp_total;
    let text_payload = headers + text_content;

    let rodata_off = align_up(text_payload, PAGE);

    // ---- virtual addresses / section bases --------------------------------
    let text_base = BASE + headers; // runtime .text, then JS code
    let rodata_base = BASE + rodata_off;

    // JS function code addresses (text). Computed before the data layout
    // because the function-name table serialized into .rodata records each
    // function's entry address.
    let mut func_addr = vec![0u64; n];
    let mut acc = text_base + obj.text.len() as u64;
    for i in 0..n {
        func_addr[i] = acc;
        acc += split[i] as u64;
    }

    // ---- serialize the print tables into .rodata --------------------------
    // Two length-prefixed, offset-based tables (no embedded pointers, so no
    // relocations): the shape field-name table and the function
    // entry-address -> name table. `runtime.c` walks them by offset.
    //
    // A shape entry is `[u32 ctor_len][ctor bytes][u32 n_fields]` followed by
    // that many `[u32 len][bytes]` field names. The constructor prefix leads the
    // entry so the walk can reach the field names without a second table, and a
    // shape with no prefix stores `ctor_len == 0`.
    //
    // **This layout is frozen**: a `-o` image bakes the `runtime.c` that exists
    // at emit time, which need not be the one that matches this emitter (see
    // `compile_runtime`), so a reader that predates a new block must keep
    // parsing this table exactly as it always did. Everything new therefore goes
    // in a table of its own with its own published pointer (the per-shape
    // field-kind block below, and the body ranges in the data segment).
    let mut rodata: Vec<u8> = obj.rodata.clone();
    let shape_tbl_addr = rodata_base + rodata.len() as u64;
    {
        let mut b: Vec<u8> = Vec::new();
        b.extend_from_slice(&(tables.shape_names.len() as u32).to_le_bytes());
        for (i, names) in tables.shape_names.iter().enumerate() {
            let ctor = tables.shape_ctors.get(i).map(String::as_str).unwrap_or("");
            b.extend_from_slice(&(ctor.len() as u32).to_le_bytes());
            b.extend_from_slice(ctor.as_bytes());
            b.extend_from_slice(&(names.len() as u32).to_le_bytes());
            for nm in names {
                b.extend_from_slice(&(nm.len() as u32).to_le_bytes());
                b.extend_from_slice(nm.as_bytes());
            }
        }
        rodata.extend_from_slice(&b);
    }

    // ---- the per-shape field-kind block ------------------------------------
    // One entry per shape id: `[u32 n_fields]`, then one `PK_*` rendering code
    // per field, then the shape id of the class it `extends` (`0xFFFF` for
    // none). Read by `runtime.c`'s `shape_kind_code` through
    // `jx_shape_kinds_ptr`; a zero pointer means "no block", which degrades
    // every field to the value probe.
    //
    // This is what makes a class instance's fields render the way node does in a
    // *standalone* image. Their values are written by the constructor the
    // lowering synthesises (`fn C(this)`) — a different function from the one
    // that allocates the object — so `ensure_alloc_kinds`, which scans one
    // function's stores, proves nothing for them; the image's `fmt_obj` would
    // probe each word and print `true` as `1` and `2.5` as `4612811918334230528`
    // (its IEEE-754 bit pattern). The in-memory renderer resolves those slots
    // from the process-wide per-shape table (`x86_64::shape_field_kind`); this
    // serialises exactly those answers — inherited slots included, resolved
    // through the shape's `extends` link and the name-prefix rule — so the two
    // renderers take the same decision from the same proof.
    let shape_kinds_addr = rodata_base + rodata.len() as u64;
    {
        let mut b: Vec<u8> = Vec::new();
        b.extend_from_slice(&(tables.shape_names.len() as u32).to_le_bytes());
        for (i, names) in tables.shape_names.iter().enumerate() {
            b.extend_from_slice(&(names.len() as u32).to_le_bytes());
            for slot in 0..names.len() {
                b.push(crate::backend::x86_64::shape_field_kind_code(i as u16, slot));
            }
            let parent = crate::backend::x86_64::shape_parent_shape(i as u16).unwrap_or(u16::MAX);
            b.extend_from_slice(&parent.to_le_bytes());
        }
        rodata.extend_from_slice(&b);
    }

    let func_tbl_addr = rodata_base + rodata.len() as u64;
    {
        let mut b: Vec<u8> = Vec::new();
        b.extend_from_slice(&(tables.func_names.len() as u32).to_le_bytes());
        for (i, nm) in tables.func_names.iter().enumerate() {
            let addr = func_addr.get(i).copied().unwrap_or(0);
            b.extend_from_slice(&addr.to_le_bytes());
            b.extend_from_slice(&(nm.len() as u32).to_le_bytes());
            b.extend_from_slice(nm.as_bytes());
        }
        rodata.extend_from_slice(&b);
    }
    let rodata_len = rodata.len() as u64;

    let data_off = align_up(rodata_off + rodata_len, PAGE);

    // ---- where each function's constant pool lands in the data segment -----
    // **Every pool starts on a 16-byte boundary, and this is a correctness
    // requirement, not a nicety.** A body that allocates carries its bump-heap
    // arena as the tail of its own pool slice (`[pool data][8-byte bump
    // pointer][HEAP_SIZE]`), and `backend::x86_64` 8-aligns the pool's *end*
    // before appending that tail (`align_data(8)` before `pool_len` is read), so
    // the arena begins at `pool_start + (a multiple of 8)`. The emitted code
    // then requires every object address it hands to `GuardShape`/
    // `GuardElemKind` to be 8-aligned — `guard_is_object` tests the low three
    // bits, because the header word's low bits are the type tag — so a pool that
    // starts off an 8-byte boundary makes *every* allocation in that body
    // unaligned and the first shape guard of the first such program traps at run
    // time.
    //
    // Measured, before this: `function f(){ return {a:null}; } print(f().a);`
    // emitted an image that died with `runtime trap 0 (a guard failed)` while
    // both in-memory tiers printed `null`. Cause: `"null"` is five bytes and
    // `<main>`'s pool therefore ended three bytes off a boundary, so `f`'s pool
    // (packed straight after it) started unaligned and `f`'s arena inherited it.
    // The in-memory path never showed it because it does not execute this body
    // (`tiers::dispatch` compiles it, but T2/T1 are what run), which is exactly
    // how a "works in memory, traps as a standalone binary" divergence arises.
    //
    // The padding is internal to this writer: the pools' addresses are only ever
    // reached through the `data_relocs` re-resolution below and the body-ranges
    // table, both computed from these offsets, so no baked offset changes and an
    // image written by an older emitter keeps its old layout (and an older
    // `runtime.c` reading a new image learns the real addresses from the table).
    let mut pool_rel = vec![0u64; n];
    let mut pacc = align_up(obj.data.len() as u64, 16);
    for i in 0..n {
        // 16, not 8: the in-memory buffer places each pool at
        // `Encoder::data_base()` (`x86_64.rs`), which rounds the code length up
        // to 16, and the pool's own internal offsets are relative to that. Using
        // the same alignment keeps every internal offset of an emitted pool on
        // the boundary the compiler assumed, and 16-aligned is 8-aligned, which
        // is what the bump arena and `guard_is_object` actually require.
        pacc = align_up(pacc, 16);
        pool_rel[i] = pacc;
        pacc += pool_len[i] as u64;
    }
    // Fail closed rather than emit an image that traps on its first allocation.
    // `pool_len` is `pool data + 8 + HEAP_SIZE` for a body that allocates, and
    // the backend 8-aligns the pool's end, so the check below is satisfied by
    // construction; it exists so that a future change to either side of that
    // contract refuses the program instead of producing a silently-wrong image.
    for i in 0..n {
        if pool_len[i] as u64 >= 8 + HEAP_SIZE && (pool_rel[i] + pool_len[i] as u64) % 8 != 0 {
            let name = tables.func_names.get(i).map(String::as_str).unwrap_or("<anonymous>");
            return Err(format!(
                "`{name}` cannot be emitted as a standalone `-o` image: its constant pool is \
                 {} bytes, which does not end on an 8-byte boundary, so the bump-heap arena \
                 appended to it would start misaligned and every object it allocates would be \
                 rejected by the first shape guard (this program runs correctly in memory)",
                pool_len[i]
            ));
        }
    }
    // The globals area follows the pools; the body table follows the globals.
    let globals_rel = align_up(pacc, 8);

    // The body table rides at the end of the data segment, after the pools and
    // the globals area (see the `BODY_TABLE` block below): its entries are the
    // pools' own addresses, which are fixed by `data_off` and the pool lengths
    // alone, so nothing here is circular.
    let body_tbl_rel = align_up(globals_rel + globals_len as u64, 8);
    let body_tbl_size = BODY_TABLE_HEADER + BODY_TABLE_ENTRY * n as u64;
    let data_payload = body_tbl_rel + body_tbl_size;

    let data_end = data_off + data_payload;
    let bss_vaddr = align_up(BASE + data_end, PAGE);
    let bss_size = obj.bss_size as u64;

    let data_base_addr = BASE + data_off;
    let bss_base = bss_vaddr;

    let sec_base = |idx: u16| -> Option<u64> {
        match obj.sec_names.get(&idx).map(|s| s.as_str()) {
            Some(".text") => Some(text_base),
            Some(".rodata") => Some(rodata_base),
            Some(".data") => Some(data_base_addr),
            Some(".bss") => Some(bss_base),
            _ => None,
        }
    };
    let sym_addr = |name: &str| -> Option<u64> {
        let (shndx, value) = *sym_by_name.get(name)?;
        sec_base(shndx).map(|b| b + value)
    };

    // JS function pool addresses (data), from the 16-aligned placement computed
    // before `data_off` needed the segment's full size.
    let pool_addr: Vec<u64> = (0..n).map(|i| data_base_addr + pool_rel[i]).collect();
    let globals_addr = data_base_addr + globals_rel;
    let body_tbl_addr = data_base_addr + body_tbl_rel;
    let main_entry = func_addr[0];
    let entry = sym_addr("_start").ok_or_else(|| "runtime has no _start".to_string())?;

    // ---- build the text image ---------------------------------------------
    let mut text = vec![0u8; text_payload as usize];
    text[headers as usize..headers as usize + obj.text.len()].copy_from_slice(&obj.text);
    for i in 0..n {
        let dst = (func_addr[i] - BASE) as usize;
        text[dst..dst + split[i]].copy_from_slice(&functions[i].code[..split[i]]);
    }

    // ---- apply the runtime object's own relocations -----------------------
    for (r_off, r_sym, r_addend, r_type) in &obj.text_relocs {
        if *r_type != R_X86_64_PC32 && *r_type != R_X86_64_PLT32 {
            continue; // only rip-relative references occur in this object
        }
        let sym = &obj.symbols[*r_sym];
        let base = match sec_base(sym.1) {
            Some(b) => b,
            None => continue,
        };
        let s = base + sym.2;
        let place = text_base + r_off;
        let val = (s as i64 + r_addend - place as i64) as u32;
        let dst = (place - BASE) as usize;
        text[dst..dst + 4].copy_from_slice(&val.to_le_bytes());
    }

    // ---- rewrite the JS code's baked-in external addresses -----------------
    // Map each baked-in host address to its runtime symbol's final address.
    let mut ext: Vec<(u64, u64)> = extern_symbols()
        .iter()
        .filter_map(|(name, host)| sym_addr(name).map(|rt| (*host as u64, rt)))
        .collect();
    // An out-of-line body's entry is the third kind of baked address: the
    // caller's `movabs rdi` names the driver process's mapping, and the image
    // has to name the `.jx.spp` section instead.
    for (j, b) in bodies.iter().enumerate() {
        ext.push((b.host, spp_addr[j]));
    }
    for i in 0..n {
        let base = (func_addr[i] - BASE) as usize;
        let end = split[i];
        if end < 8 {
            continue;
        }
        let mut x = 0usize;
        while x + 8 <= end {
            let cur = rd_u64(&text, base + x);
            if let Some((_, rt)) = ext.iter().find(|(host, _)| *host == cur) {
                text[base + x..base + x + 8].copy_from_slice(&rt.to_le_bytes());
            }
            x += 1;
        }
    }

    // ---- fail closed: no unrelocatable host-helper address may survive ------
    // The rewrite above can only resolve the names `extern_symbols` carries. Any
    // *other* host helper the backend materialised — a `FuncAddr` in the
    // reserved `HOST_HELPER_FID_BASE` range — is an address inside the driver
    // process, and an image that kept it would jump into nothing the moment the
    // call ran: a silently-broken build, the worst possible outcome, because the
    // compile reports success. The driver refuses such a program up front
    // (`bin/jx.rs`, with a message naming the helper), so this scan is the
    // backstop for every other way a helper address can reach the code — a pass
    // that clones a `FuncAddr`, an IC that bakes a helper, a new lowering path.
    //
    // It is a scan of the *emitted bytes*, which is the only statement that is
    // true of the image by construction rather than by argument.
    {
        use crate::backend::x86_64::{host_helper_addr, FID_NOW, HOST_HELPER_FID_BASE};
        let mut dangling: Vec<(u64, u32)> = Vec::new();
        let last = FID_NOW - HOST_HELPER_FID_BASE;
        for off in 0..=last {
            let fid = HOST_HELPER_FID_BASE + off;
            if relocated_host_helper(fid).is_some() {
                continue;
            }
            // Two addresses mean the same thing here: the *host* address the
            // backend baked (still there when nothing rewrote it), and the
            // image-side address of the helper's own symbol (there when
            // `extern_symbols` did rewrite it — `jx_eval_compile` is exactly that
            // case, because `runtime.c` defines a decliner for it). Either one in
            // the emitted code is a call this image cannot honour.
            if let Some(host) = host_helper_addr(fid) {
                dangling.push((host as u64, fid));
            }
            let (sym, _) = host_helper_feature(fid);
            if let Some(rt) = sym_addr(sym) {
                dangling.push((rt, fid));
            }
        }
        for i in 0..n {
            let base = (func_addr[i] - BASE) as usize;
            let end = split[i];
            if end < 8 {
                continue;
            }
            let mut x = 0usize;
            while x + 8 <= end {
                let cur = rd_u64(&text, base + x);
                if let Some(&(_, fid)) = dangling.iter().find(|(host, _)| *host == cur) {
                    let (helper, feature) = host_helper_feature(fid);
                    let name = tables
                        .func_names
                        .get(i)
                        .map(String::as_str)
                        .unwrap_or("<anonymous>");
                    return Err(format!(
                        "cannot emit a standalone `-o` image: `{name}` carries the address of the \
                         runtime helper `{helper}` (needed for {feature}), which the freestanding \
                         runtime an emitted image carries does not implement, so the image would \
                         jump outside itself when that call ran. Run the program with \
                         `jx <file>` to execute it on the in-memory tiers"
                    ));
                }
                x += 1;
            }
        }
    }

    // ---- rewrite the bodies' own baked addresses, then place them ----------
    // A body resolves against the same runtime-symbol table, plus the emitted
    // functions' code and its sibling bodies' images — a body that calls a JS
    // function bakes that function's entry exactly as the caller does.
    let mut ranges: Vec<(u64, u64, u64)> = Vec::new();
    for i in 0..n {
        if functions[i].code_ptr.is_null() {
            continue;
        }
        let lo = functions[i].code_ptr as u64;
        ranges.push((lo, lo + split[i] as u64, func_addr[i]));
    }
    for (j, b) in bodies.iter().enumerate() {
        ranges.push((b.host, b.host + b.image.len() as u64, spp_addr[j]));
    }
    for (j, b) in bodies.iter_mut().enumerate() {
        rewrite_body_image(&mut b.image, &ext, &ranges, &vmas).map_err(|e| {
            format!(
                "a parallel (SPP-certified Doall) loop is not supported in a standalone `-o` \
                 build: {}",
                e
            )
        })?;
        let dst = (spp_addr[j] - BASE) as usize;
        text[dst..dst + b.image.len()].copy_from_slice(&b.image);
    }

    // ---- fill FuncAddr / GlobalBase holes ---------------------------------
    for i in 0..n {
        let base = (func_addr[i] - BASE) as usize;
        for (imm_off, fid) in &functions[i].func_patches {
            let idx = (*fid as usize).saturating_sub(1);
            if let Some(&tgt) = func_addr.get(idx) {
                let dst = base + *imm_off;
                if dst + 8 <= text.len() {
                    text[dst..dst + 8].copy_from_slice(&tgt.to_le_bytes());
                }
            }
        }
        for imm_off in &functions[i].global_patches {
            let dst = base + *imm_off;
            if dst + 8 <= text.len() {
                text[dst..dst + 8].copy_from_slice(&globals_addr.to_le_bytes());
            }
        }
    }

    // ---- re-resolve the JS code's rip-relative pool references -------------
    for i in 0..n {
        let base = (func_addr[i] - BASE) as usize;
        for (instr_off, pool_off) in &functions[i].data_relocs {
            let disp = (pool_addr[i] + *pool_off as u64) as i64
                - (func_addr[i] + *instr_off as u64 + 4) as i64;
            let dst = base + *instr_off as usize;
            if dst + 4 <= text.len() {
                text[dst..dst + 4].copy_from_slice(&(disp as u32).to_le_bytes());
            }
        }
    }

    // ---- build the data image ---------------------------------------------
    let mut data = vec![0u8; data_payload as usize];
    data[..obj.data.len()].copy_from_slice(&obj.data);
    for i in 0..n {
        let dst = (pool_addr[i] - data_base_addr) as usize;
        data[dst..dst + pool_len[i]].copy_from_slice(&functions[i].code[split[i]..]);
    }

    // ---- patch the runtime's config symbols -------------------------------
    if let Some(a) = sym_addr("jx_main_ptr") {
        let dst = (a - data_base_addr) as usize;
        data[dst..dst + 8].copy_from_slice(&main_entry.to_le_bytes());
    }
    if let Some(a) = sym_addr("jx_echo") {
        let dst = (a - data_base_addr) as usize;
        data[dst] = echo_mode;
    }
    if let Some(a) = sym_addr("jx_shape_names_ptr") {
        let dst = (a - data_base_addr) as usize;
        data[dst..dst + 8].copy_from_slice(&shape_tbl_addr.to_le_bytes());
    }
    if let Some(a) = sym_addr("jx_shape_kinds_ptr") {
        let dst = (a - data_base_addr) as usize;
        data[dst..dst + 8].copy_from_slice(&shape_kinds_addr.to_le_bytes());
    }
    if let Some(a) = sym_addr("jx_func_names_ptr") {
        let dst = (a - data_base_addr) as usize;
        data[dst..dst + 8].copy_from_slice(&func_tbl_addr.to_le_bytes());
    }

    // ---- the body table ---------------------------------------------------
    // One entry per emitted function: its constant pool's slice of the data
    // segment, and where its bump-heap arena starts (0 when the function never
    // allocates). `runtime.c`'s probe classifies an unproven value word by these
    // ranges — a live-heap pointer is an object or an array, a pool address is a
    // string or a function — which is how the standalone renderer reproduces the
    // in-memory helper's "which mapping is this word in" test. Two things depend
    // on it being *exact* rather than a proximity guess:
    //
    //   * a value a constructor allocated lives in a *different* body from the
    //     object being printed (its own pool and arena), which the old
    //     ±16 MiB-around-the-container window missed — a nested object then
    //     printed as its pointer;
    //   * the arena is a 16 MiB zero-filled reserve inside the image's low
    //     address range, so a plain integer such as 20 000 000 used to read a
    //     zeroed header and print `[]`. The bump pointer (the arena's first 8
    //     bytes, 0 until the body allocates) bounds the live part.
    {
        let mut b: Vec<u8> = Vec::with_capacity(body_tbl_size as usize);
        b.extend_from_slice(&BODY_TABLE_MAGIC.to_le_bytes());
        b.extend_from_slice(&(n as u32).to_le_bytes());
        for i in 0..n {
            let lo = pool_addr[i];
            let end = lo + pool_len[i] as u64;
            // A body that allocates carries the arena as the tail of its pool
            // slice: `[pool data][8-byte bump][HEAP_SIZE]`. Everything before it
            // is the constant pool.
            let heap_start = if pool_len[i] as u64 >= 8 + HEAP_SIZE {
                end - (8 + HEAP_SIZE)
            } else {
                0
            };
            let pool_hi = if heap_start != 0 { heap_start } else { end };
            b.extend_from_slice(&lo.to_le_bytes());
            b.extend_from_slice(&pool_hi.to_le_bytes());
            b.extend_from_slice(&heap_start.to_le_bytes());
        }
        let dst = (body_tbl_addr - data_base_addr) as usize;
        if dst + b.len() <= data.len() {
            data[dst..dst + b.len()].copy_from_slice(&b);
        }
    }
    if let Some(a) = sym_addr("jx_body_ranges_ptr") {
        let dst = (a - data_base_addr) as usize;
        data[dst..dst + 8].copy_from_slice(&body_tbl_addr.to_le_bytes());
    }

    // ---- assemble the file: header, phdrs, segments, shstrtab, shdrs -------
    // Section names (index 0 is the null section).
    let shstrtab: &[u8] = b"\0.text\0.rodata\0.data\0.bss\0.jx.spp\0.shstrtab\0";
    // Byte offset of a section name within shstrtab (each name is NUL-led).
    let off = |s: &str| -> u32 {
        let full = String::from_utf8_lossy(shstrtab);
        full.find(&format!("\0{}", s)).unwrap() as u32 + 1
    };

    let shstrtab_off = data_end;
    let shdr_off = align_up(shstrtab_off + shstrtab.len() as u64, 8);
    let shnum: u64 = 7; // null, .text, .rodata, .data, .bss, .jx.spp, .shstrtab
    let shstrndx: u64 = 6;
    let file_len = shdr_off + shnum * 64;

    let mut out = vec![0u8; file_len as usize];

    // ---- ELF header ----
    out[0..4].copy_from_slice(b"\x7fELF");
    out[4] = 2; // ELFCLASS64
    out[5] = 1; // ELFDATA2LSB
    out[6] = 1; // EV_CURRENT
    out[7] = 0; // ELFOSABI_NONE
    wr_u16(&mut out, 0x10, ET_EXEC);
    wr_u16(&mut out, 0x12, EM_X86_64);
    wr_u32(&mut out, 0x14, 1); // e_version
    wr_u64(&mut out, 0x18, entry); // e_entry
    wr_u64(&mut out, 0x20, 64); // e_phoff
    wr_u64(&mut out, 0x28, shdr_off); // e_shoff
    wr_u32(&mut out, 0x30, 0); // e_flags
    wr_u16(&mut out, 0x34, 64); // e_ehsize
    wr_u16(&mut out, 0x36, 56); // e_phentsize
    wr_u16(&mut out, 0x38, phnum as u16); // e_phnum
    wr_u16(&mut out, 0x3a, 64); // e_shentsize
    wr_u16(&mut out, 0x3c, shnum as u16); // e_shnum
    wr_u16(&mut out, 0x3e, shstrndx as u16); // e_shstrndx

    // ---- program headers ----
    let mut ph = |i: u64, flags: u32, offset: u64, vaddr: u64, filesz: u64, memsz: u64| {
        let o = (64 + i * 56) as usize;
        wr_u32(&mut out, o, PT_LOAD);
        wr_u32(&mut out, o + 4, flags);
        wr_u64(&mut out, o + 8, offset);
        wr_u64(&mut out, o + 16, vaddr);
        wr_u64(&mut out, o + 24, vaddr); // p_paddr
        wr_u64(&mut out, o + 32, filesz);
        wr_u64(&mut out, o + 40, memsz);
        wr_u64(&mut out, o + 48, PAGE); // p_align
    };
    ph(0, PF_R | PF_X, 0, BASE, text_payload, text_payload);
    ph(1, PF_R, rodata_off, rodata_base, rodata_len, rodata_len);
    ph(2, PF_R | PF_W, data_off, data_base_addr, data_payload, data_payload);
    ph(3, PF_R | PF_W, data_end, bss_vaddr, 0, bss_size);

    // ---- segment contents ----
    // Copy the text content past the ELF header + phdrs (already written into
    // out[0..headers]); copying the whole `text` would clobber them.
    out[headers as usize..text_payload as usize].copy_from_slice(&text[headers as usize..]);
    out[rodata_off as usize..rodata_off as usize + rodata.len()].copy_from_slice(&rodata);
    out[data_off as usize..data_off as usize + data.len()].copy_from_slice(&data);
    out[shstrtab_off as usize..shstrtab_off as usize + shstrtab.len()].copy_from_slice(shstrtab);

    // ---- section headers ----
    let mut shdr = |i: u64, name: u32, ty: u32, flags: u64, addr: u64, offset: u64, size: u64| {
        let o = (shdr_off + i * 64) as usize;
        wr_u32(&mut out, o, name);
        wr_u32(&mut out, o + 4, ty);
        wr_u64(&mut out, o + 8, flags);
        wr_u64(&mut out, o + 16, addr);
        wr_u64(&mut out, o + 24, offset);
        wr_u64(&mut out, o + 32, size);
        wr_u32(&mut out, o + 40, 0); // sh_link
        wr_u32(&mut out, o + 44, 0); // sh_info
        wr_u64(&mut out, o + 48, 1); // sh_addralign
        wr_u64(&mut out, o + 56, 0); // sh_entsize
    };
    shdr(0, 0, 0, 0, 0, 0, 0); // SHT_NULL
    shdr(1, off(".text"), SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, text_base, headers, text_content);
    shdr(2, off(".rodata"), SHT_PROGBITS, SHF_ALLOC, rodata_base, rodata_off, rodata_len);
    shdr(3, off(".data"), SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, data_base_addr, data_off, data_payload);
    shdr(4, off(".bss"), SHT_NOBITS, SHF_ALLOC | SHF_WRITE, bss_vaddr, data_end, bss_size);
    // The SPP out-of-line bodies, inside the same executable segment as `.text`
    // (same file offset range, same protections) — a body's constant pool is
    // read, never written, so nothing here needs a writable+executable region.
    shdr(
        5,
        off(".jx.spp"),
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        spp_base,
        (spp_base - BASE) as u64,
        spp_total,
    );
    shdr(6, off(".shstrtab"), SHT_STRTAB, 0, 0, shstrtab_off, shstrtab.len() as u64);

    Ok(out)
}

// ------------------------- little-endian writers ---------------------------

fn wr_u16(b: &mut [u8], o: usize, v: u16) {
    b[o..o + 2].copy_from_slice(&v.to_le_bytes());
}
fn wr_u32(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}
fn wr_u64(b: &mut [u8], o: usize, v: u64) {
    b[o..o + 8].copy_from_slice(&v.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Metal trap site must be rewritable in a standalone artifact.
    ///
    /// Emitted code ends a failed guard with `call jx_trap` + `unreachable`,
    /// and the address the backend baked for that call is rewritten to the
    /// runtime symbol's final address. Both halves of that rewrite have to
    /// exist: the host address in `extern_symbols()` and the definition in
    /// `runtime.c`'s object. A missing entry on either side leaves an
    /// artifact whose trap site calls nowhere — which is exactly the
    /// production blocker this closes.
    #[test]
    fn jx_trap_resolves_in_the_standalone_runtime() {
        let names: Vec<&str> = extern_symbols().into_iter().map(|(n, _)| n).collect();
        assert!(
            names.contains(&"jx_trap"),
            "jx_trap must be rewritable in an emitted artifact, got {names:?}"
        );

        let obj = parse_obj(runtime_obj_bytes().expect("the runtime object must compile"))
            .expect("the runtime object must parse");
        let defined = obj
            .symbols
            .iter()
            .find(|(name, shndx, _)| name == "jx_trap" && *shndx != 0)
            .unwrap_or_else(|| panic!("runtime.c must define jx_trap, got {:?}", obj.symbols));
        assert_ne!(
            defined.1, 0,
            "jx_trap must be defined, not merely declared, in runtime.c"
        );
    }

    /// The `jx_rt_*` family must be rewritable in a standalone artifact, and
    /// the merged runtime object must actually define every name
    /// `extern_symbols()` claims for it.
    ///
    /// Both halves matter. A name in `extern_symbols()` that the merged
    /// object does not define is silently skipped by the rewrite, so an image
    /// that baked that host address would keep it — a jump into the *build
    /// machine's* address space, which is exactly the class of bug the
    /// standalone path exists to prevent. A definition with no
    /// `extern_symbols()` entry is the mirror image: nothing rewrites the
    /// baked address to it.
    ///
    /// These three are the family members with no implementation of their own
    /// (`metal_dispatch` holds the in-process shims; the Metal artifact's
    /// support TU holds the other eight). The support TU supplies the
    /// standalone half as weak decliners, which is why they resolve here at
    /// all.
    #[test]
    fn the_runtime_helper_family_resolves_in_the_standalone_runtime() {
        const FAMILY: [&str; 3] = ["jx_rt_call", "jx_rt_pin_root", "jx_rt_root_shape"];

        let names: Vec<&str> = extern_symbols().into_iter().map(|(n, _)| n).collect();
        for sym in FAMILY {
            assert!(
                names.contains(&sym),
                "{sym} must be rewritable in an emitted artifact, got {names:?}"
            );
        }

        let obj = parse_obj(runtime_obj_bytes().expect("the runtime object must compile"))
            .expect("the runtime object must parse");
        for sym in FAMILY {
            let defined = obj
                .symbols
                .iter()
                .find(|(name, shndx, _)| name == sym && *shndx != 0)
                .unwrap_or_else(|| {
                    panic!(
                        "the merged runtime object must define {sym}, got {:?}",
                        obj.symbols
                    )
                });
            assert_ne!(
                defined.1, 0,
                "{sym} must be defined, not merely declared, by the support TU"
            );
        }
    }

    /// The support TU must be freestanding: it defines the family and imports
    /// nothing.
    ///
    /// An import would make the object — and every image that links it —
    /// depend on a symbol nothing in a standalone image provides, which is the
    /// one failure mode a decliner must never introduce. Three returns and no
    /// statics is the whole reason the TU is written the way it is.
    ///
    /// The symbols are read straight off `.symtab` rather than through
    /// [`parse_obj`]: a TU with no string literals has no `.rodata` section at
    /// all, which is ordinary for `cc -c` output and not something the
    /// production parser — which links `runtime.c`'s object, where the section
    /// always exists — has any reason to tolerate.
    #[test]
    fn the_support_shim_imports_nothing() {
        let bytes = runtime_support_shim_object().expect("the support TU must compile");
        let syms = support_symbols(bytes);

        for (name, shndx) in &syms {
            assert!(
                name.is_empty() || *shndx != 0,
                "the support TU must be freestanding, but it imports `{name}`"
            );
        }
        for sym in ["jx_rt_call", "jx_rt_pin_root", "jx_rt_root_shape"] {
            assert!(
                syms.iter().any(|(name, shndx)| name == sym && *shndx != 0),
                "the support TU must define {sym}, got {syms:?}"
            );
        }
    }

    /// The libc primitives the Metal lowering references must be *defined* by
    /// the support TU, as real implementations.
    ///
    /// `memset` and its four siblings are what LLVM emits for a zero-fill or
    /// a structure copy, so a native unit that zeroes an array imports the
    /// name and a standalone artifact has no libc to resolve it. These are
    /// implementations rather than decliners, and the test says so the only
    /// way the bytes can: each is defined, strong (a weak definition would
    /// drop out of the link against anything stronger), and far past the size
    /// of a decliner's single return.
    #[test]
    fn the_support_shim_defines_the_libc_primitives() {
        const PRIMITIVES: [&str; 5] = ["memset", "memcpy", "memmove", "memcmp", "strlen"];

        let bytes = runtime_support_shim_object().expect("the support TU must compile");
        let syms = support_symbol_details(bytes);

        for sym in PRIMITIVES {
            let (_, shndx, bind, size) = syms
                .iter()
                .find(|(name, _, _, _)| name == sym)
                .unwrap_or_else(|| panic!("the support TU must define {sym}, got {syms:?}"));
            assert_ne!(*shndx, 0, "{sym} must be defined, not imported");
            assert_eq!(*bind, 1, "{sym} must be a strong definition (STB_GLOBAL)");
            assert!(
                *size > 16,
                "{sym} is {size} bytes: a decliner, not an implementation"
            );
        }
    }

    /// The libc primitives must be rewritable in a standalone artifact, and
    /// the merged runtime object must define every name `extern_symbols()`
    /// claims for it — the same two-halves invariant the `jx_rt_*` family
    /// test pins.
    ///
    /// A registered name the merged object does not define is silently
    /// skipped by the rewrite, so an image that baked that host address would
    /// keep it — a jump into the build machine's address space. A definition
    /// with no entry is the mirror image: nothing rewrites the baked address
    /// to it.
    #[test]
    fn the_libc_primitives_resolve_in_the_standalone_runtime() {
        const PRIMITIVES: [&str; 5] = ["memset", "memcpy", "memmove", "memcmp", "strlen"];

        let names: Vec<&str> = extern_symbols().into_iter().map(|(n, _)| n).collect();
        for sym in PRIMITIVES {
            assert!(
                names.contains(&sym),
                "{sym} must be rewritable in an emitted artifact, got {names:?}"
            );
        }

        let obj = parse_obj(runtime_obj_bytes().expect("the runtime object must compile"))
            .expect("the runtime object must parse");
        for sym in PRIMITIVES {
            let defined = obj
                .symbols
                .iter()
                .find(|(name, shndx, _)| name == sym && *shndx != 0)
                .unwrap_or_else(|| {
                    panic!(
                        "the merged runtime object must define {sym}, got {:?}",
                        obj.symbols
                            .iter()
                            .map(|(n, s, _)| format!("{n}:{s}"))
                            .collect::<Vec<_>>()
                    )
                });
            assert_ne!(
                defined.1, 0,
                "{sym} must be defined, not merely declared, by the support TU"
            );
        }
    }

    /// The merged runtime object — `runtime.c` plus the support TU — must
    /// import nothing, now that the support TU defines the libc primitives.
    ///
    /// This is the property that keeps a standalone `-o` image linkable at
    /// all: the mini-linker below resolves the object's own rip-relative
    /// relocations and nothing else, so an import would be a reference
    /// nothing in the image answers. The primitives are the interesting case:
    /// their byte loops are exactly the shape a compiler turns back into
    /// `memset`/`memcpy` calls, which is why `compile_runtime` passes
    /// `-fno-builtin` and `-fno-tree-loop-distribute-patterns`.
    #[test]
    fn the_merged_runtime_object_imports_nothing() {
        let obj = parse_obj(runtime_obj_bytes().expect("the runtime object must compile"))
            .expect("the runtime object must parse");
        let imports: Vec<&str> = obj
            .symbols
            .iter()
            .filter(|(name, shndx, _)| *shndx == 0 && !name.is_empty())
            .map(|(name, _, _)| name.as_str())
            .collect();
        assert!(
            imports.is_empty(),
            "the merged runtime object imports {imports:?}"
        );
    }

    /// `(name, st_shndx)` for every symbol in a relocatable object's
    /// `.symtab`. Section symbols carry an empty name, exactly as
    /// [`parse_obj`] records them; `st_shndx == 0` is `SHN_UNDEF`, an import.
    fn support_symbols(bytes: &[u8]) -> Vec<(String, u16)> {
        assert!(bytes.len() >= 64 && &bytes[0..4] == b"\x7fELF", "not an ELF file");
        let shoff = rd_u64(bytes, 0x28) as usize;
        let shentsize = rd_u16(bytes, 0x3a) as usize;
        let shnum = rd_u16(bytes, 0x3c) as usize;
        let shstrndx = rd_u16(bytes, 0x3e) as usize;
        let shstr_hdr = shoff + shstrndx * shentsize;
        let shstr_off = rd_u64(bytes, shstr_hdr + 0x18) as usize;
        let shstr_size = rd_u64(bytes, shstr_hdr + 0x20) as usize;
        let sec_name = |name_off: u32| -> String {
            let s = shstr_off + name_off as usize;
            let mut e = s;
            while e < shstr_off + shstr_size && bytes[e] != 0 {
                e += 1;
            }
            String::from_utf8_lossy(&bytes[s..e]).into_owned()
        };
        // `.symtab` and the string table its `sh_link` points at.
        let mut symtab: Option<(usize, usize, u32)> = None;
        for i in 0..shnum {
            let o = shoff + i * shentsize;
            if sec_name(rd_u32(bytes, o)) == ".symtab" {
                symtab = Some((
                    rd_u64(bytes, o + 0x18) as usize,
                    rd_u64(bytes, o + 0x20) as usize,
                    rd_u32(bytes, o + 0x28),
                ));
            }
        }
        let (sym_off, sym_size, str_idx) = symtab.expect("the object has no .symtab");
        let str_hdr = shoff + str_idx as usize * shentsize;
        let str_off = rd_u64(bytes, str_hdr + 0x18) as usize;
        let str_size = rd_u64(bytes, str_hdr + 0x20) as usize;
        let sym_name = |name_off: u32| -> String {
            let s = str_off + name_off as usize;
            let mut e = s;
            while e < str_off + str_size && bytes[e] != 0 {
                e += 1;
            }
            String::from_utf8_lossy(&bytes[s..e]).into_owned()
        };
        let mut out = Vec::new();
        let mut o = sym_off;
        while o + 24 <= sym_off + sym_size {
            out.push((sym_name(rd_u32(bytes, o)), rd_u16(bytes, o + 6)));
            o += 24;
        }
        out
    }

    /// `(name, st_shndx, st_bind, st_size)` for every symbol in a
    /// relocatable object's `.symtab`.
    ///
    /// `st_bind` is `st_info`'s high nibble (1 = `STB_GLOBAL`, 2 =
    /// `STB_WEAK`); `st_size` is the definition's byte count, which is what
    /// tells a real implementation from a decliner's single return.
    fn support_symbol_details(bytes: &[u8]) -> Vec<(String, u16, u8, u64)> {
        assert!(bytes.len() >= 64 && &bytes[0..4] == b"\x7fELF", "not an ELF file");
        let shoff = rd_u64(bytes, 0x28) as usize;
        let shentsize = rd_u16(bytes, 0x3a) as usize;
        let shnum = rd_u16(bytes, 0x3c) as usize;
        let shstrndx = rd_u16(bytes, 0x3e) as usize;
        let shstr_hdr = shoff + shstrndx * shentsize;
        let shstr_off = rd_u64(bytes, shstr_hdr + 0x18) as usize;
        let shstr_size = rd_u64(bytes, shstr_hdr + 0x20) as usize;
        let sec_name = |name_off: u32| -> String {
            let s = shstr_off + name_off as usize;
            let mut e = s;
            while e < shstr_off + shstr_size && bytes[e] != 0 {
                e += 1;
            }
            String::from_utf8_lossy(&bytes[s..e]).into_owned()
        };
        let mut symtab: Option<(usize, usize, u32)> = None;
        for i in 0..shnum {
            let o = shoff + i * shentsize;
            if sec_name(rd_u32(bytes, o)) == ".symtab" {
                symtab = Some((
                    rd_u64(bytes, o + 0x18) as usize,
                    rd_u64(bytes, o + 0x20) as usize,
                    rd_u32(bytes, o + 0x28),
                ));
            }
        }
        let (sym_off, sym_size, str_idx) = symtab.expect("the object has no .symtab");
        let str_hdr = shoff + str_idx as usize * shentsize;
        let str_off = rd_u64(bytes, str_hdr + 0x18) as usize;
        let str_size = rd_u64(bytes, str_hdr + 0x20) as usize;
        let sym_name = |name_off: u32| -> String {
            let s = str_off + name_off as usize;
            let mut e = s;
            while e < str_off + str_size && bytes[e] != 0 {
                e += 1;
            }
            String::from_utf8_lossy(&bytes[s..e]).into_owned()
        };
        let mut out = Vec::new();
        let mut o = sym_off;
        while o + 24 <= sym_off + sym_size {
            out.push((
                sym_name(rd_u32(bytes, o)),
                rd_u16(bytes, o + 6),
                bytes[o + 4] >> 4,
                rd_u64(bytes, o + 16),
            ));
            o += 24;
        }
        out
    }

    // ------------------------------------------------------------------
    // The SPP out-of-line bodies
    // ------------------------------------------------------------------

    /// Map `bytes` read+write+execute, the way the backend maps a compiled
    /// body, and return the mapping's base. Leaked: a test process has no
    /// reason to unmap it, and the address has to stay valid.
    fn map_rwx(bytes: &[u8]) -> u64 {
        extern "C" {
            fn mmap(
                addr: *mut std::ffi::c_void,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                off: i64,
            ) -> *mut std::ffi::c_void;
        }
        const PROT_RWX: i32 = 1 | 2 | 4;
        const MAP_PRIVATE_ANON: i32 = 0x02 | 0x20;
        let page = 4096usize;
        let len = (bytes.len() + page - 1) / page * page;
        // SAFETY: a fresh anonymous mapping of `len` bytes; the result is
        // checked before anything is written through it.
        let p = unsafe { mmap(std::ptr::null_mut(), len, PROT_RWX, MAP_PRIVATE_ANON, -1, 0) };
        assert!(p as isize != -1, "mmap for the synthetic body failed");
        // SAFETY: `p` maps at least `bytes.len()` writable bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p as *mut u8, bytes.len()) };
        p as u64
    }

    /// The page-rounded length the backend's mapper would choose for `len`.
    fn page_round(len: usize) -> u64 {
        let page = 4096u64;
        ((len as u64 + page - 1) / page * page).max(page)
    }

    /// The argument setup `emit_parallel_call` produces, in its order: the
    /// body's entry in `rdi`, the loop's bounds and the parameter block, the
    /// helper's address in `rax`, an indirect call.
    fn parallel_call_code(body: u64) -> Vec<u8> {
        let mut c: Vec<u8> = Vec::new();
        c.extend_from_slice(&[0x48, 0xBF]); // movabs rdi, body
        c.extend_from_slice(&body.to_le_bytes());
        c.extend_from_slice(&[0x48, 0xC7, 0xC6, 0, 0, 0, 0]); // mov rsi, 0
        c.extend_from_slice(&[0x48, 0xC7, 0xC2, 0x10, 0, 0, 0]); // mov rdx, 16
        c.extend_from_slice(&[0x48, 0xC7, 0xC1, 1, 0, 0, 0]); // mov rcx, 1
        c.extend_from_slice(&[0x49, 0x89, 0xE0]); // mov r8, rsp
        c.extend_from_slice(&[0x49, 0xC7, 0xC1, 1, 0, 0, 0]); // mov r9, 1
        c.extend_from_slice(&[0x48, 0xB8]); // movabs rax, helper
        c.extend_from_slice(&parallel_helper_host().to_le_bytes());
        c.extend_from_slice(&[0xFF, 0xD0]); // call rax
        c.extend_from_slice(&[0x48, 0x31, 0xC0, 0xC3]); // xor rax, rax; ret
        c
    }

    /// A minimal out-of-line body: a prologue, a `movabs`-baked call to
    /// `target`, a rip-relative read of one pool constant, and a `ret`.
    fn synthetic_body(target: u64) -> Vec<u8> {
        let mut b: Vec<u8> = Vec::new();
        b.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5]); // push rbp; mov rbp,rsp
        b.extend_from_slice(&[0x48, 0xB8]); // movabs rax, target
        b.extend_from_slice(&target.to_le_bytes());
        b.extend_from_slice(&[0xFF, 0xD0]); // call rax
        while b.len() % 16 != 0 {
            b.push(0x90);
        }
        // `movsd xmm0, [rip+disp]` over the pool's one constant.
        let load = b.len();
        b.extend_from_slice(&[0xF2, 0x0F, 0x10, 0x05, 0, 0, 0, 0]);
        let pool = b.len();
        b.extend_from_slice(&2.0f64.to_le_bytes());
        let disp = pool as i64 - (load as i64 + 8);
        b[load + 4..load + 8].copy_from_slice(&(disp as i32).to_le_bytes());
        b.extend_from_slice(&[0x48, 0x31, 0xC0, 0x5D, 0xC3]); // xor rax,rax; pop rbp; ret
        b
    }

    /// The SPP helper must be rewritable in a standalone artifact, and the
    /// merged runtime object must actually define it.
    ///
    /// A certified-`Doall` loop is replaced by a call to `jxrt_parallel_for`,
    /// so every program the bridge acts on bakes the helper's host address —
    /// and that address is a Rust function in `x86_64`, which `runtime.c` does
    /// not define. Without both halves the artifact would call into the build
    /// machine, which is exactly what the standalone path exists to prevent.
    #[test]
    fn jxrt_parallel_for_resolves_in_the_standalone_runtime() {
        let names: Vec<&str> = extern_symbols().into_iter().map(|(n, _)| n).collect();
        assert!(
            names.contains(&"jxrt_parallel_for"),
            "jxrt_parallel_for must be rewritable in an emitted artifact, got {names:?}"
        );

        let obj = parse_obj(runtime_obj_bytes().expect("the runtime object must compile"))
            .expect("the runtime object must parse");
        let defined = obj
            .symbols
            .iter()
            .find(|(name, shndx, _)| name == "jxrt_parallel_for" && *shndx != 0)
            .unwrap_or_else(|| {
                panic!(
                    "the runtime object must define jxrt_parallel_for, got {:?}",
                    obj.symbols
                )
            });
        assert_ne!(
            defined.1, 0,
            "jxrt_parallel_for must be defined, not merely declared"
        );
    }

    /// The body entry is the `movabs rdi` immediate that precedes the helper's.
    ///
    /// The immediates around it — the loop's bounds, the thread count — are
    /// small integers no mapping covers, so the mapping test is what singles
    /// the body out. A `mov rdi, imm32` form must be found too.
    #[test]
    fn body_entry_before_finds_the_movabs_rdi_immediate() {
        let body = map_rwx(&[0xC3]);
        let vmas = read_vmas();
        assert!(in_rwx_vma(body, &vmas), "the synthetic body must be mapped rwx");

        let code = parallel_call_code(body);
        let helper_off = code
            .windows(8)
            .position(|w| w == parallel_helper_host().to_le_bytes())
            .expect("the synthetic caller must bake the helper's address");
        assert_eq!(body_entry_before(&code, helper_off, &vmas), Some(body));

        // Nothing baked before the helper: no body, and the caller refuses.
        let bare = parallel_call_code(0);
        let off = bare
            .windows(8)
            .position(|w| w == parallel_helper_host().to_le_bytes())
            .unwrap();
        assert_eq!(body_entry_before(&bare, off, &vmas), None);
    }

    /// A body's image is recovered with its constant pool still attached, and
    /// the rip-relative displacement that reads the pool still resolves.
    ///
    /// That is the whole reason the two are emitted contiguously: the encoder
    /// appends the pool to the same buffer, so keeping them together needs no
    /// relocation of their own.
    #[test]
    fn read_body_image_keeps_the_code_and_the_pool_together() {
        let image = synthetic_body(0);
        let host = map_rwx(&image);
        let vmas = read_vmas();
        let hi = host + page_round(image.len());
        let got = read_body_image(host, hi, &vmas).expect("a well-formed body must be recovered");
        assert!(
            got.len() >= image.len(),
            "the recovered image is shorter than the body: {} < {}",
            got.len(),
            image.len()
        );
        assert_eq!(&got[..image.len()], &image[..], "the body's bytes moved");
        // The pool constant survives, so the `movsd` still reads 2.0.
        let pool = image.len() - 13;
        assert_eq!(
            f64::from_le_bytes(got[pool..pool + 8].try_into().unwrap()),
            2.0,
            "the pool constant was trimmed off the end"
        );
    }

    /// A body whose tail is a fresh page of zeros running to the end of its own
    /// mapping carries a bump heap, and a bump heap cannot live in the
    /// read-only+executable text segment — so it is refused rather than
    /// emitted as a body that would write to read-only memory.
    #[test]
    fn a_body_carrying_a_bump_heap_is_refused() {
        let mut image = synthetic_body(0);
        image.extend_from_slice(&[0u8; 4096]); // the heap's first page
        let host = map_rwx(&image);
        let vmas = read_vmas();
        let hi = host + page_round(image.len());
        let err = read_body_image(host, hi, &vmas)
            .expect_err("a body with a bump heap must be refused, not emitted");
        assert!(
            err.contains("bump heap"),
            "the refusal must name the reason, got: {}",
            err
        );
    }

    /// A `movabs`-baked address the image does not define is a refusal.
    ///
    /// The probe is an address inside this test binary's own executable text:
    /// a live mapping, so the body's reference is a real jump, and a symbol
    /// nothing in the artifact defines. Emitting anyway would produce a body
    /// that jumps into the build machine.
    #[test]
    fn a_body_referencing_an_undefined_symbol_is_refused() {
        let vmas = read_vmas();
        let bogus = read_body_image as *const () as usize as u64;
        assert!(
            in_exec_vma(bogus, &vmas),
            "the probe address must be inside an executable mapping"
        );
        let mut image = synthetic_body(bogus);
        let err = rewrite_body_image(&mut image, &[], &[], &vmas)
            .expect_err("a body referencing an undefined symbol must be refused");
        assert!(
            err.contains("does not define"),
            "the refusal must name the reason, got: {}",
            err
        );

        // The same body with the reference resolved is accepted, and the
        // immediate is rewritten to what it resolves to.
        let target = 0x0040_0000u64;
        let mut ok = synthetic_body(bogus);
        rewrite_body_image(&mut ok, &[(bogus, target)], &[], &vmas)
            .expect("a resolvable reference must be rewritten");
        let off = ok
            .windows(2)
            .position(|w| w == [0x48, 0xB8])
            .expect("the movabs is still in the body");
        assert_eq!(
            u64::from_le_bytes(ok[off + 2..off + 10].try_into().unwrap()),
            target,
            "the baked address was not rewritten"
        );

        // A large integer that is not an address at all is left alone.
        let mut plain = synthetic_body(0x5000_0000);
        rewrite_body_image(&mut plain, &[], &[], &vmas).expect("a non-address immediate is data");
    }
}
