// Standalone ELF emission tests -- the `-o` path.
//
// For each numeric kernel: `jx <k>.js -o <tmp>` then run the emitted binary and
// assert its stdout and exit code match `jx <k>.js` exactly. Plus a trap-path
// test (in-memory vs standalone) and an ELF-structure test that parses the
// emitted header the way `readelf` would.
//
// The suite is fast: each kernel runs in ~200 ms and the runtime object is
// compiled once per test process (cached in `backend::elf`).

use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

fn jx() -> &'static str {
    env!("CARGO_BIN_EXE_jx")
}

fn crate_path(rel: &str) -> String {
    format!("{}/{}", env!("CARGO_MANIFEST_DIR"), rel)
}

struct Run {
    stdout: String,
    stderr: String,
    code: i32,
}

fn run(cmd: &str, args: &[&str]) -> Run {
    let out = Command::new(cmd)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn `{}`: {}", cmd, e));
    Run {
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        code: out.status.code().unwrap_or(-1),
    }
}

/// A unique scratch path (the machine is shared; cargo test runs these on
/// parallel threads, so no two emits may collide).
static SEQ: AtomicU64 = AtomicU64::new(0);

fn scratch(tag: &str, ext: &str) -> String {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("jx_elf_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    dir.join(format!("{}_{}.{}", tag, n, ext))
        .to_string_lossy()
        .into_owned()
}

/// Emit `src` to a standalone binary and run it.
fn emit_and_run(src: &str, tag: &str) -> Run {
    let out = scratch(tag, "bin");
    let emit = run(jx(), &[src, "-o", &out]);
    assert_eq!(emit.code, 0, "emit failed: {}", emit.stderr);
    let r = run(&out, &[]);
    let _ = std::fs::remove_file(&out);
    r
}

/// Run `cmd` with an empty environment.
///
/// A standalone artifact must not depend on anything the build process had: no
/// `PATH`, no `JX_*` knob, no locale. `env -i` is the strongest form of that
/// claim that needs no container.
fn run_clean(cmd: &str) -> Run {
    run("env", &["-i", cmd])
}

/// Run `cmd` with `vars` added to the environment.
fn run_with(cmd: &str, args: &[&str], vars: &[(&str, &str)]) -> Run {
    let out = std::process::Command::new(cmd)
        .args(args)
        .envs(vars.iter().copied())
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn `{}`: {}", cmd, e));
    Run {
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        code: out.status.code().unwrap_or(-1),
    }
}

/// One PT_LOAD segment: `(flags, vaddr, filesz, memsz)`.
fn load_segments(b: &[u8]) -> Vec<(u32, u64, u64, u64)> {
    let e_phoff = u64::from_le_bytes(b[0x20..0x28].try_into().unwrap()) as usize;
    let e_phentsize = u16::from_le_bytes([b[0x36], b[0x37]]) as usize;
    let e_phnum = u16::from_le_bytes([b[0x38], b[0x39]]) as usize;
    let mut out = Vec::new();
    for i in 0..e_phnum {
        let o = e_phoff + i * e_phentsize;
        out.push((
            u32::from_le_bytes(b[o + 4..o + 8].try_into().unwrap()),
            u64::from_le_bytes(b[o + 16..o + 24].try_into().unwrap()),
            u64::from_le_bytes(b[o + 32..o + 40].try_into().unwrap()),
            u64::from_le_bytes(b[o + 40..o + 48].try_into().unwrap()),
        ));
    }
    out
}

/// One section header's `(flags, address, file offset, size)`.
fn section_header(b: &[u8], want: &str) -> Option<(u64, u64, u64, u64)> {
    let bytes = section_bytes(b, want)?;
    let e_shoff = u64::from_le_bytes(b[0x28..0x30].try_into().ok()?) as usize;
    let e_shentsize = u16::from_le_bytes([b[0x3a], b[0x3b]]) as usize;
    let e_shnum = u16::from_le_bytes([b[0x3c], b[0x3d]]) as usize;
    let e_shstrndx = u16::from_le_bytes([b[0x3e], b[0x3f]]) as usize;
    let hdr = e_shoff + e_shstrndx * e_shentsize;
    let str_off = u64::from_le_bytes(b[hdr + 0x18..hdr + 0x20].try_into().ok()?) as usize;
    let str_size = u64::from_le_bytes(b[hdr + 0x20..hdr + 0x28].try_into().ok()?) as usize;
    let name_at = |off: u32| -> Option<&str> {
        let s = str_off + off as usize;
        let mut e = s;
        while e < str_off + str_size && b[e] != 0 {
            e += 1;
        }
        std::str::from_utf8(b.get(s..e)?).ok()
    };
    for i in 0..e_shnum {
        let o = e_shoff + i * e_shentsize;
        if name_at(u32::from_le_bytes(b.get(o..o + 4)?.try_into().ok()?))? != want {
            continue;
        }
        return Some((
            u64::from_le_bytes(b.get(o + 8..o + 0x10)?.try_into().ok()?),
            u64::from_le_bytes(b.get(o + 0x10..o + 0x18)?.try_into().ok()?),
            u64::from_le_bytes(b.get(o + 0x18..o + 0x20)?.try_into().ok()?),
            bytes.len() as u64,
        ));
    }
    None
}

/// The trap id embedded in a `runtime trap <id> (a guard failed)` message, or
/// in the in-memory driver's `jx: native guard trap <id>: ...` spelling. The
/// two paths decorate the same failure differently — the standalone runtime
/// prints the bare message and exits, the driver prefixes `jx: ` and appends
/// its own policy note after a colon — so the id is the part that must agree.
/// Only the leading digit run is taken, so a trailing `:` or ` (` does not
/// become part of the id.
fn trap_id(stderr: &str) -> Option<String> {
    for key in ["runtime trap ", "guard trap "] {
        if let Some(i) = stderr.find(key) {
            let rest = &stderr[i + key.len()..];
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !digits.is_empty() {
                return Some(digits);
            }
        }
    }
    None
}

fn assert_kernel_matches(kernel: &str) {
    let src = crate_path(&format!("bench/jx/{}.js", kernel));
    let inmem = run(jx(), &[&src]);
    assert_eq!(inmem.code, 0, "in-memory run of {} failed: {}", kernel, inmem.stderr);
    let standalone = emit_and_run(&src, kernel);
    assert_eq!(
        standalone.stdout, inmem.stdout,
        "stdout mismatch for {}: standalone {:?} vs in-memory {:?}",
        kernel, standalone.stdout, inmem.stdout
    );
    assert_eq!(
        standalone.code, inmem.code,
        "exit-code mismatch for {}: standalone {} vs in-memory {}",
        kernel, standalone.code, inmem.code
    );
}

#[test]
fn elf_fib() {
    assert_kernel_matches("fib");
}

#[test]
fn elf_mandelbrot() {
    assert_kernel_matches("mandelbrot");
}

#[test]
fn elf_fannkuch() {
    assert_kernel_matches("fannkuch");
}

#[test]
fn elf_spectral() {
    assert_kernel_matches("spectral");
}

#[test]
fn elf_nbody() {
    assert_kernel_matches("nbody");
}

/// A program that traps must report the same trap id and exit code standalone
/// as it does in memory. Deep recursion is the trap that fires on both paths
/// with the same id: the native stack guard traps (STACK_OVERFLOW_TRAP), and
/// the in-memory driver's interpreter re-run then hits its own call-depth
/// limit, so the driver reports the same trap and exits 1. (A division by
/// zero is *not* such a program: `5 / 0` is `Infinity` in JS, so the in-memory
/// fallback prints it and exits 0.)
///
/// What is asserted here is deliberately policy-independent. The standalone
/// runtime's contract is fixed: it prints whatever the program printed before
/// the trap, reports `runtime trap <id> (a guard failed)`, and exits 1. The
/// in-memory driver owns the fallback policy — whether it replays the rest of
/// the program in the interpreter, and what it says when it declines to — so
/// the only invariants that hold across both are: the same trap id, the same
/// exit code, and that the in-memory run printed at least everything the
/// standalone run printed before the same trap. Asserting exact stdout
/// equality would freeze the driver's fallback policy into this suite, which
/// is not what the artifact path is being checked for.
#[test]
fn elf_trap_path() {
    let src = scratch("trap", "js");
    std::fs::write(&src, "print(1);\nfunction f(n) { return f(n + 1) + 1; }\nprint(f(0));\nprint(999);\n").unwrap();

    let inmem = run(jx(), &[&src]);
    let standalone = emit_and_run(&src, "trap");

    assert_eq!(standalone.code, inmem.code, "trap exit codes differ");
    assert_eq!(inmem.code, 1, "expected the in-memory trap to exit 1");
    assert_eq!(
        standalone.stdout, "1\n",
        "the standalone runtime must stop at the trap, got {:?}",
        standalone.stdout
    );
    assert!(
        inmem.stdout.starts_with(&standalone.stdout),
        "in-memory stdout {:?} lost the standalone prefix {:?}",
        inmem.stdout, standalone.stdout
    );

    let sa_id = trap_id(&standalone.stderr).expect("standalone printed no trap message");
    let ia_id = trap_id(&inmem.stderr).expect("in-memory printed no trap message");
    assert_eq!(sa_id, ia_id, "trap ids differ");
    assert!(
        standalone
            .stderr
            .contains(&format!("runtime trap {} (a guard failed)", sa_id)),
        "standalone trap message malformed: {}",
        standalone.stderr
    );
    let _ = std::fs::remove_file(&src);
}

/// The T2 object program end to end through the artifact path.
///
/// `let o = {a: 1.5}; return o.a;` is admitted by the Metal scalar bridge: it
/// allocates an ordinary object, writes one Float64 own-data field and reads
/// it back. Emitting it as a standalone ELF and running that binary proves
/// the whole chain the three production blockers sat on:
///
///   * the emitted code ends every runtime-helper call with a `call jx_trap`
///     failure exit, so the artifact only links because `runtime.c` defines
///     `jx_trap` and `extern_symbols()` rewrites the baked address to it
///     (blocker 1);
///   * the allocation shim resolves the object's layout through the layout
///     table and the collector's pointer mask, so the object only answers
///     correctly if the shape the emitted code allocates is registered in
///     both, and they agree (blocker 3);
///   * the helpers resolve their roots through a native runtime scope, which
///     the driver enters around native execution (blocker 2).
///
/// The artifact's answer must be the driver's answer for the same program.
#[test]
fn elf_object_program() {
    let src = scratch("obj", "js");
    std::fs::write(
        &src,
        "function main() {\n  let o = {a: 1.5};\n  return o.a;\n}\nmain();\n",
    )
    .unwrap();

    let inmem = run(jx(), &[&src]);
    assert_eq!(inmem.code, 0, "in-memory object run failed: {}", inmem.stderr);
    let standalone = emit_and_run(&src, "obj");

    assert_eq!(
        standalone.code, 0,
        "standalone object run failed: {}",
        standalone.stderr
    );
    assert_eq!(
        standalone.stdout, "1.5\n",
        "the object program must print 1.5, got {:?}",
        standalone.stdout
    );
    assert_eq!(
        standalone.stdout, inmem.stdout,
        "object stdout differs: standalone {:?} vs in-memory {:?}",
        standalone.stdout, inmem.stdout
    );
    let _ = std::fs::remove_file(&src);
}

/// Parse the emitted ELF the way `readelf` does and assert the structural
/// fields: a valid ELF64 EXEC/x86-64 header, four PT_LOAD segments with the
/// intended permissions (R+X text, R+O rodata, RW data, RWX-free bss), the
/// entry point inside the executable segment, and the five named sections.
#[test]
fn elf_structure() {
    let src = crate_path("bench/jx/fib.js");
    let out = scratch("struct", "bin");
    let emit = run(jx(), &[&src, "-o", &out]);
    assert_eq!(emit.code, 0, "emit failed: {}", emit.stderr);
    let b = std::fs::read(&out).unwrap();
    let _ = std::fs::remove_file(&out);

    // --- ELF header ---
    assert_eq!(&b[0..4], b"\x7fELF", "bad magic");
    assert_eq!(b[4], 2, "not ELFCLASS64");
    assert_eq!(b[5], 1, "not little-endian");
    assert_eq!(u16::from_le_bytes([b[0x10], b[0x11]]), 2, "not ET_EXEC");
    assert_eq!(u16::from_le_bytes([b[0x12], b[0x13]]), 62, "not EM_X86_64");
    let e_entry = u64::from_le_bytes(b[0x18..0x20].try_into().unwrap());
    let e_phoff = u64::from_le_bytes(b[0x20..0x28].try_into().unwrap());
    let e_shoff = u64::from_le_bytes(b[0x28..0x30].try_into().unwrap());
    let e_phentsize = u16::from_le_bytes([b[0x36], b[0x37]]);
    let e_phnum = u16::from_le_bytes([b[0x38], b[0x39]]);
    let e_shentsize = u16::from_le_bytes([b[0x3a], b[0x3b]]);
    let e_shnum = u16::from_le_bytes([b[0x3c], b[0x3d]]);
    let e_shstrndx = u16::from_le_bytes([b[0x3e], b[0x3f]]);
    assert_eq!(e_phoff, 64, "program headers not right after the ELF header");
    assert_eq!(e_phentsize, 56, "bad phentsize");
    assert_eq!(e_shentsize, 64, "bad shentsize");
    assert_eq!(e_phnum, 4, "expected four PT_LOAD segments");
    assert_eq!(e_shnum, 7, "expected seven section headers (null + 6)");

    // --- program headers: collect (flags, vaddr, filesz, memsz) ---
    let mut segs = Vec::new();
    for i in 0..e_phnum as usize {
        let o = e_phoff as usize + i * e_phentsize as usize;
        let p_type = u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let p_flags = u32::from_le_bytes(b[o + 4..o + 8].try_into().unwrap());
        let p_vaddr = u64::from_le_bytes(b[o + 16..o + 24].try_into().unwrap());
        let p_filesz = u64::from_le_bytes(b[o + 32..o + 40].try_into().unwrap());
        let p_memsz = u64::from_le_bytes(b[o + 40..o + 48].try_into().unwrap());
        assert_eq!(p_type, 1, "segment {} is not PT_LOAD", i);
        segs.push((p_flags, p_vaddr, p_filesz, p_memsz));
    }
    const PF_X: u32 = 1;
    const PF_W: u32 = 2;
    const PF_R: u32 = 4;
    // seg 0: R+X text; seg 1: R+O rodata; seg 2: RW data; seg 3: RWX-free bss.
    assert_eq!(segs[0].0, PF_R | PF_X, "text segment not R+X");
    assert_eq!(segs[1].0, PF_R, "rodata segment not R+O");
    assert_eq!(segs[2].0, PF_R | PF_W, "data segment not RW");
    assert_eq!(segs[3].0, PF_R | PF_W, "bss segment not RW");
    assert_eq!(segs[3].0 & PF_X, 0, "bss segment must be RWX-free");
    assert_eq!(segs[3].2, 0, "bss segment must carry no file bytes");
    assert!(segs[3].3 > 0, "bss segment must reserve memory");
    // Entry point lies inside the executable text segment.
    let (_, tvaddr, tfilesz, _) = segs[0];
    assert!(
        e_entry >= tvaddr && e_entry < tvaddr + tfilesz,
        "entry {:#x} not inside the text segment [{:#x}, {:#x})",
        e_entry,
        tvaddr,
        tvaddr + tfilesz
    );

    // --- section headers: the five named sections exist with the right types.
    let shhdr = e_shoff as usize + e_shstrndx as usize * e_shentsize as usize;
    let shstr_off = u64::from_le_bytes(b[shhdr + 0x18..shhdr + 0x20].try_into().unwrap()) as usize;
    let shstr_size = u64::from_le_bytes(b[shhdr + 0x20..shhdr + 0x28].try_into().unwrap()) as usize;
    let strtab = &b[shstr_off..shstr_off + shstr_size];
    let sec_name = |name_off: u32| -> String {
        let s = name_off as usize;
        let mut e = s;
        while e < strtab.len() && strtab[e] != 0 {
            e += 1;
        }
        String::from_utf8_lossy(&strtab[s..e]).into_owned()
    };
    let mut found = std::collections::HashSet::new();
    for i in 0..e_shnum as usize {
        let o = e_shoff as usize + i * e_shentsize as usize;
        let name_off = u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let nm = sec_name(name_off);
        if !nm.is_empty() {
            found.insert(nm);
        }
    }
    for want in [".text", ".rodata", ".data", ".bss", ".jx.spp", ".shstrtab"] {
        assert!(found.contains(want), "missing section {}", want);
    }
}

/// The bytes of a named section in an ELF64 file, or `None` when the file has
/// no such section. A `SHT_NOBITS` section reserves memory but carries no file
/// bytes, so it reads as empty.
fn section_bytes<'b>(b: &'b [u8], want: &str) -> Option<&'b [u8]> {
    if b.len() < 64 || &b[0..4] != b"\x7fELF" || b[4] != 2 {
        return None;
    }
    let e_shoff = u64::from_le_bytes(b[0x28..0x30].try_into().ok()?) as usize;
    let e_shentsize = u16::from_le_bytes([b[0x3a], b[0x3b]]) as usize;
    let e_shnum = u16::from_le_bytes([b[0x3c], b[0x3d]]) as usize;
    let e_shstrndx = u16::from_le_bytes([b[0x3e], b[0x3f]]) as usize;
    let hdr = e_shoff + e_shstrndx * e_shentsize;
    let str_off = u64::from_le_bytes(b[hdr + 0x18..hdr + 0x20].try_into().ok()?) as usize;
    let str_size = u64::from_le_bytes(b[hdr + 0x20..hdr + 0x28].try_into().ok()?) as usize;
    let name_at = |off: u32| -> Option<&str> {
        let s = str_off + off as usize;
        let mut e = s;
        while e < str_off + str_size && b[e] != 0 {
            e += 1;
        }
        std::str::from_utf8(b.get(s..e)?).ok()
    };
    for i in 0..e_shnum {
        let o = e_shoff + i * e_shentsize;
        let name_off = u32::from_le_bytes(b.get(o..o + 4)?.try_into().ok()?);
        if name_at(name_off)? != want {
            continue;
        }
        const SHT_NOBITS: u32 = 8;
        if u32::from_le_bytes(b.get(o + 4..o + 8)?.try_into().ok()?) == SHT_NOBITS {
            return Some(&[]);
        }
        let off = u64::from_le_bytes(b.get(o + 0x18..o + 0x20)?.try_into().ok()?) as usize;
        let size = u64::from_le_bytes(b.get(o + 0x20..o + 0x28)?.try_into().ok()?) as usize;
        return b.get(off..off + size);
    }
    None
}

/// The standalone `-o` image must carry the `jx_rt_*` family, not only the
/// helpers `runtime.c` happens to define.
///
/// `extern_symbols()` rewrites a baked host address to the runtime symbol of
/// the same name, and an entry the merged object does not define is *skipped*
/// — so a family member with no definition in the image is a baked address
/// left pointing into the build process, which is the exact class of bug the
/// standalone path exists to prevent. The support TU
/// (`backend::elf::RUNTIME_SUPPORT_SHIM_SOURCE`) closes it, so its code has to
/// be in the emitted image byte for byte.
#[test]
fn elf_image_carries_the_runtime_helper_family() {
    let support = jx_ir::backend::elf::runtime_support_shim_object()
        .expect("the runtime-helper support TU must compile");
    let support_text = section_bytes(support, ".text").expect("the support object has no .text");
    assert!(
        !support_text.is_empty(),
        "the support TU compiled to an empty .text"
    );

    let out = scratch("rtfamily", "bin");
    let emit = run(jx(), &[&crate_path("bench/jx/fib.js"), "-o", &out]);
    assert_eq!(emit.code, 0, "emit failed: {}", emit.stderr);
    let image = std::fs::read(&out).unwrap();
    let _ = std::fs::remove_file(&out);

    assert!(
        image.windows(support_text.len()).any(|w| w == support_text),
        "the emitted image does not carry the runtime-helper support TU's code"
    );
}

/// Two emissions of the same program must be byte-identical.
///
/// The `-o` path compiles a C translation unit at emission time. A
/// process-local *name* reaching that object's `STT_FILE` symbol would make
/// every emit differ — and an AOT artifact cache keyed on content would miss
/// every time. The names are fixed and uniqueness comes from the scratch
/// directory, so the bytes must not move.
#[test]
fn elf_emits_are_deterministic() {
    let src = crate_path("bench/jx/fib.js");
    let a = scratch("det_a", "bin");
    let b = scratch("det_b", "bin");
    for out in [&a, &b] {
        let emit = run(jx(), &[&src, "-o", out]);
        assert_eq!(emit.code, 0, "emit failed: {}", emit.stderr);
    }
    let ba = std::fs::read(&a).unwrap();
    let bb = std::fs::read(&b).unwrap();
    let _ = std::fs::remove_file(&a);
    let _ = std::fs::remove_file(&b);
    assert_eq!(ba.len(), bb.len(), "two emits of one program differ in size");
    assert!(
        ba == bb,
        "two emits of the same program are not byte-identical"
    );
}

// ---------------------------------------------------------------------------
// The SPP out-of-line bodies.
//
// A loop the SPP bridge certifies `Doall` is not emitted as itself: the
// backend synthesises an out-of-line body holding the loop's blocks, leaks it
// into a mapping of the driver process's own, and replaces the loop with a
// call to `jxrt_parallel_for`. The body is not one of the functions handed to
// the emitter, so a standalone `-o` image used to have to refuse the program
// outright. It now carries the body as a `.jx.spp` section inside the
// executable text segment, with the two baked host addresses — the body's
// entry and the helper's — rewritten to what they resolve to in the image.
// ---------------------------------------------------------------------------

/// The audit's `rt_map_f64_2048.js` shape: a runtime-bounded `PackedDouble`
/// element-wise map. The bound is `a.length`, so the plan is runtime-bounded
/// and carries a guard rather than a compile-time trip count — which is also
/// why the workload gate cannot rule it out and the body is always emitted.
fn spp_map_source() -> String {
    let mut a = String::from("let a=[");
    for i in 0..2048usize {
        if i > 0 {
            a.push(',');
        }
        // 0.2 + 0.6 * ((i * 7) % 13): the audit's own value pattern, so the
        // oracle is the one the audit used.
        a.push_str(&format!(
            "{:.2}",
            0.2 + 0.6 * ((i * 7) % 13) as f64
        ));
    }
    a.push_str("];");
    format!(
        "function f(a){{for(let i=0;i<a.length;i=i+1){{a[i]=a[i]*2.0+1.0;}}return a[3];}}{}print(f(a));",
        a
    )
}

/// Write the SPP workload to a scratch file and return its path.
fn spp_map_file() -> String {
    let src = scratch("spp_map", "js");
    std::fs::write(&src, spp_map_source()).expect("write the SPP workload");
    src
}

/// A standalone artifact carries the out-of-line body, and a fresh
/// environment-free process runs it to the same answer.
///
/// This is the gap: the body lives in a mapping only the driver process owns,
/// so the emitter used to refuse the program. What has to hold now is that
/// the body is *in the image*, in an executable section, and that the two
/// addresses the caller baked — the body's entry and `jxrt_parallel_for`'s —
/// were rewritten to the image's own, because a binary that jumps to the build
/// machine's address space is worse than one that refuses.
#[test]
fn elf_spp_body_artifact_runs_standalone() {
    let src = spp_map_file();
    let inmem = run(jx(), &[&src]);
    assert_eq!(inmem.code, 0, "in-memory run failed: {}", inmem.stderr);
    assert!(!inmem.stdout.is_empty(), "the workload must print");

    let out = scratch("spp_map", "bin");
    let emit = run(jx(), &[&src, "-o", &out]);
    assert_eq!(emit.code, 0, "emit failed: {}", emit.stderr);
    let image = std::fs::read(&out).unwrap();

    // The body is in the image, in its own section, and that section is
    // allocated and executable.
    let spp = section_bytes(&image, ".jx.spp").expect("the image must carry a .jx.spp section");
    assert!(!spp.is_empty(), "the .jx.spp section is empty");
    let (flags, addr, off, size) =
        section_header(&image, ".jx.spp").expect("the .jx.spp section header");
    const SHF_ALLOC: u64 = 2;
    const SHF_EXECINSTR: u64 = 4;
    /// The emitter's non-PIE base.
    const BASE: u64 = 0x400000;
    assert_eq!(flags & (SHF_ALLOC | SHF_EXECINSTR), SHF_ALLOC | SHF_EXECINSTR);
    // ... and inside the one executable PT_LOAD segment, with no separate
    // writable+executable region anywhere in the image.
    const PF_X: u32 = 1;
    const PF_W: u32 = 2;
    let segs = load_segments(&image);
    let text = segs
        .iter()
        .find(|(f, v, sz, _)| f & PF_X != 0 && addr >= *v && addr < *v + *sz)
        .expect("the .jx.spp section is not inside an executable segment");
    assert_eq!(text.0 & PF_W, 0, "the segment holding the bodies is writable");
    assert_eq!(segs.iter().filter(|(f, _, _, _)| f & PF_X != 0 && f & PF_W != 0).count(), 0);
    assert_eq!(size, spp.len() as u64);
    assert_eq!(off, addr - BASE, "the section's file offset does not match its address");

    // A fresh, environment-free process runs it and prints the same thing.
    let standalone = run_clean(&out);
    assert_eq!(
        standalone.stdout, inmem.stdout,
        "standalone {:?} vs in-memory {:?}",
        standalone.stdout, inmem.stdout
    );
    assert_eq!(standalone.code, inmem.code, "standalone stderr: {}", standalone.stderr);

    // node is the semantic oracle, when it is installed.
    let node = std::process::Command::new("node")
        .arg("-e")
        .arg(spp_map_source().replace("print(", "console.log("))
        .output();
    if let Ok(node) = node {
        if node.status.success() {
            let want = String::from_utf8_lossy(&node.stdout);
            assert_eq!(
                standalone.stdout.trim_end(),
                want.trim_end(),
                "node disagrees with the standalone artifact"
            );
        }
    }
    let _ = std::fs::remove_file(&out);
    let _ = std::fs::remove_file(&src);
}

/// The same program with the bridge off emits the scalar loop instead, so the
/// difference between the two images is exactly what the out-of-line body
/// costs — and it is small.
///
/// The image is dominated by the program's 16 MiB bump heap either way, which
/// is the point of measuring against the bridge-off emit rather than against
/// an absolute number.
#[test]
fn elf_spp_body_costs_a_small_section() {
    let src = spp_map_file();
    let on = scratch("spp_on", "bin");
    let off = scratch("spp_off", "bin");
    for (out, vars) in [(&on, &[][..]), (&off, &[("JX_SPP_OFF", "1")][..])] {
        let emit = run_with(jx(), &[&src, "-o", out.as_str()], vars);
        assert_eq!(emit.code, 0, "emit failed: {}", emit.stderr);
    }
    let image_on = std::fs::read(&on).unwrap();
    let image_off = std::fs::read(&off).unwrap();

    let spp = section_bytes(&image_on, ".jx.spp").expect("the image must carry a .jx.spp section");
    assert!(!spp.is_empty(), "the .jx.spp section is empty");
    let off_spp = section_bytes(&image_off, ".jx.spp");
    assert!(
        off_spp.map_or(true, |s| s.is_empty()),
        "the bridge-off image carries an out-of-line body"
    );

    // The executable segment is what grows, by at least the section — the
    // image's total size is dominated by the program's 16 MiB bump heap either
    // way, and page rounding hides a few hundred bytes at the file level.
    const PF_X: u32 = 1;
    let text_filesz = |b: &[u8]| -> u64 {
        load_segments(b)
            .iter()
            .find(|(f, _, _, _)| f & PF_X != 0)
            .map(|(_, _, sz, _)| *sz)
            .expect("the image has no executable segment")
    };
    let grew = text_filesz(&image_on) - text_filesz(&image_off);
    assert!(
        grew >= spp.len() as u64,
        "the text segment grew by {} bytes for a {}-byte body",
        grew,
        spp.len()
    );
    assert!(
        spp.len() < image_on.len() / 100,
        "the out-of-line body is {} bytes of a {}-byte image, which is not a small section",
        spp.len(),
        image_on.len()
    );
    for p in [&on, &off] {
        let _ = std::fs::remove_file(p);
    }
    let _ = std::fs::remove_file(&src);
}

/// Two emissions of an SPP program are byte-identical.
///
/// The bodies are recovered out of the driver process's own mappings, whose
/// addresses move from run to run; the image must not. An AOT artifact cache
/// keyed on content would miss every time if it did.
#[test]
fn elf_spp_emits_are_deterministic() {
    let src = spp_map_file();
    let a = scratch("spp_det_a", "bin");
    let b = scratch("spp_det_b", "bin");
    for out in [&a, &b] {
        let emit = run(jx(), &[&src, "-o", out]);
        assert_eq!(emit.code, 0, "emit failed: {}", emit.stderr);
    }
    let ba = std::fs::read(&a).unwrap();
    let bb = std::fs::read(&b).unwrap();
    let _ = std::fs::remove_file(&a);
    let _ = std::fs::remove_file(&b);
    let _ = std::fs::remove_file(&src);
    assert_eq!(ba.len(), bb.len(), "two emits of one SPP program differ in size");
    assert!(ba == bb, "two emits of the same SPP program are not byte-identical");
}

/// The scalar clone body — a whole loop's blocks copied out of line, with its
/// trap stubs calling back into the runtime — links and runs standalone too.
///
/// The vectorized body is the easy case: it is self-contained. A clone body
/// carries `movabs`-baked calls to the runtime's trap reporter, so it is the
/// one that exercises the image's own symbol resolution.
#[test]
fn elf_spp_clone_body_artifact_runs_standalone() {
    // The same shape over `PackedSmi`: the bridge cannot vectorize it, so the
    // out-of-line body is a scalar clone of the loop's blocks.
    let src = scratch("spp_smi", "js");
    let mut a = String::from("let a=[");
    for i in 0..2048usize {
        if i > 0 {
            a.push(',');
        }
        a.push_str(&i.to_string());
    }
    a.push_str("];");
    std::fs::write(
        &src,
        format!(
            "function f(a){{for(let i=0;i<a.length;i=i+1){{a[i]=a[i]*2+1;}}return a[3];}}{}print(f(a));",
            a
        ),
    )
    .expect("write the SPP clone workload");

    let inmem = run(jx(), &[&src]);
    assert_eq!(inmem.code, 0, "in-memory run failed: {}", inmem.stderr);

    let out = scratch("spp_smi", "bin");
    let emit = run(jx(), &[&src, "-o", &out]);
    assert_eq!(emit.code, 0, "emit failed: {}", emit.stderr);
    let image = std::fs::read(&out).unwrap();
    let spp = section_bytes(&image, ".jx.spp").expect("the image must carry a .jx.spp section");
    assert!(!spp.is_empty(), "the .jx.spp section is empty");

    let standalone = run_clean(&out);
    assert_eq!(
        standalone.stdout, inmem.stdout,
        "standalone {:?} vs in-memory {:?} (stderr: {})",
        standalone.stdout, inmem.stdout, standalone.stderr
    );
    assert_eq!(standalone.code, inmem.code);
    let _ = std::fs::remove_file(&out);
    let _ = std::fs::remove_file(&src);
}

// ---------------------------------------------------------------------------
// The libc primitives the support TU defines.
//
// The Metal lowering's native code references `memset` (and, for other
// shapes, `memcpy`/`memmove`/`memcmp`/`strlen`): LLVM expresses a zero-fill
// or a structure copy as a call rather than an inline loop, and a standalone
// artifact has no libc to resolve it. The support TU
// (`backend::elf::RUNTIME_SUPPORT_SHIM_SOURCE`) therefore defines them as
// real freestanding implementations — a wrong answer there is a wrong
// answer in the artifact, so they are differentially tested here against the
// host libc over every alignment and size, not merely checked for presence.
// ---------------------------------------------------------------------------

/// The primitives, and the `-D` renames that let the probe and the host
/// libc's own definitions coexist in one test executable.
const LIBC_PRIMITIVES: [(&str, &str); 5] = [
    ("memset", "jx_probe_memset"),
    ("memcpy", "jx_probe_memcpy"),
    ("memmove", "jx_probe_memmove"),
    ("memcmp", "jx_probe_memcmp"),
    ("strlen", "jx_probe_strlen"),
];

/// The differential probe: every case runs the support TU's implementation
/// and the host libc's over the same buffers and compares the results.
///
/// Guard zones on both sides of every buffer, so a write past the requested
/// length is a failure rather than a silent overwrite; source and
/// destination alignments swept independently, so the head/tail handling is
/// exercised and not just the aligned middle; `memmove` swept over
/// overlapping placements in both directions; `memcmp` swept over a
/// difference at every position.
const LIBC_PROBE_SOURCE: &str = r#"/* Differential probe for the support TU's libc primitives. */
#include <stdio.h>
#include <string.h>

void *jx_probe_memset(void *, int, unsigned long);
void *jx_probe_memcpy(void *, const void *, unsigned long);
void *jx_probe_memmove(void *, const void *, unsigned long);
int jx_probe_memcmp(const void *, const void *, unsigned long);
unsigned long jx_probe_strlen(const char *);

static int failures = 0;
static long cases = 0;

#define GUARD 32
#define MAXN 160

static unsigned char buf_a[MAXN + 2 * GUARD];
static unsigned char buf_b[MAXN + 2 * GUARD];
static unsigned char src_a[MAXN + 2 * GUARD];
static unsigned char src_b[MAXN + 2 * GUARD];

static void seed(unsigned char *b, unsigned long n, unsigned s)
{
    for (unsigned long i = 0; i < n; i++) {
        b[i] = (unsigned char)(s * 31 + i * 7 + (i >> 2));
    }
}

static void fail(const char *what, unsigned long n, unsigned long a, unsigned long b)
{
    if (failures < 20) {
        printf("FAIL %s n=%lu a=%lu b=%lu\n", what, n, a, b);
    }
    failures++;
}

/* Two identical buffer pairs, with guard zones on both sides. */
static void prepare(unsigned long n, unsigned s)
{
    seed(buf_a, n + 2 * GUARD, s);
    memcpy(buf_b, buf_a, n + 2 * GUARD);
    seed(src_a, n + 2 * GUARD, s + 101);
    memcpy(src_b, src_a, n + 2 * GUARD);
}

static int same(unsigned char *x, unsigned char *y, unsigned long n)
{
    return memcmp(x, y, n) == 0;
}

static void check_memset(void)
{
    static const int fills[] = {0, 1, 0x5a, 0xff};
    for (unsigned long n = 0; n <= 96; n++) {
        for (unsigned long da = 0; da <= 16; da++) {
            for (unsigned f = 0; f < 4; f++) {
                prepare(n, (unsigned)(n * 7 + da + fills[f]));
                void *pa = jx_probe_memset(buf_a + GUARD + da, fills[f], n);
                memset(buf_b + GUARD + da, fills[f], n);
                cases++;
                if (pa != buf_a + GUARD + da) {
                    fail("memset return", n, da, 0);
                }
                if (!same(buf_a, buf_b, n + 2 * GUARD)) {
                    fail("memset bytes", n, da, 0);
                }
            }
        }
    }
}

static void check_memcpy(void)
{
    for (unsigned long n = 0; n <= 96; n++) {
        for (unsigned long da = 0; da <= 16; da += 3) {
            for (unsigned long sa = 0; sa <= 16; sa += 5) {
                prepare(n, (unsigned)(n * 13 + da * 3 + sa));
                void *pa = jx_probe_memcpy(buf_a + GUARD + da, src_a + GUARD + sa, n);
                memcpy(buf_b + GUARD + da, src_b + GUARD + sa, n);
                cases++;
                if (pa != buf_a + GUARD + da) {
                    fail("memcpy return", n, da, sa);
                }
                if (!same(buf_a, buf_b, n + 2 * GUARD)) {
                    fail("memcpy bytes", n, da, sa);
                }
            }
        }
    }
}

static void check_memmove(void)
{
    for (unsigned long n = 0; n <= 96; n++) {
        for (unsigned long da = 0; da <= 16; da += 3) {
            for (long delta = -9; delta <= 9; delta++) {
                prepare(n, (unsigned)(n * 17 + da * 5 + delta + 9));
                /* Source and destination inside one buffer: the overlap the
                 * backward copy path exists for. */
                unsigned char *base = buf_a + GUARD;
                unsigned char *baseb = buf_b + GUARD;
                unsigned char *dsta = base + da;
                unsigned char *srca = base + da + delta;
                unsigned char *dstb = baseb + da;
                unsigned char *srcb = baseb + da + delta;
                if (srca < base || srca + n > base + MAXN + GUARD) {
                    continue;
                }
                if (dsta < base || dsta + n > base + MAXN + GUARD) {
                    continue;
                }
                void *pa = jx_probe_memmove(dsta, srca, n);
                memmove(dstb, srcb, n);
                cases++;
                if (pa != dsta) {
                    fail("memmove return", n, da, (unsigned long)(delta + 9));
                }
                if (!same(buf_a, buf_b, n + 2 * GUARD)) {
                    fail("memmove bytes", n, da, (unsigned long)(delta + 9));
                }
            }
        }
    }
}

/* Sign and zero-ness, the portable memcmp contract: the exact difference
 * is an implementation detail, the direction is not. */
static int agrees(int got, int want)
{
    return (got == 0) == (want == 0) && (got < 0) == (want < 0) && (got > 0) == (want > 0);
}

static void check_memcmp(void)
{
    for (unsigned long n = 0; n <= 96; n++) {
        for (unsigned long da = 0; da <= 16; da += 3) {
            for (unsigned long sa = 0; sa <= 16; sa += 5) {
                prepare(n, (unsigned)(n * 19 + da + sa));
                int got = jx_probe_memcmp(buf_a + GUARD + da, buf_b + GUARD + sa, n);
                int want = memcmp(buf_a + GUARD + da, buf_b + GUARD + sa, n);
                cases++;
                if (!agrees(got, want)) {
                    fail("memcmp equal", n, da, sa);
                }
                /* One byte flipped at every position: the sign must follow
                 * the first difference, whichever side is larger. */
                for (unsigned long k = 0; k < n && k < 40; k++) {
                    for (int up = 0; up < 2; up++) {
                        memcpy(buf_b, buf_a, n + 2 * GUARD);
                        unsigned char *x = buf_a + GUARD + da + k;
                        unsigned char *y = buf_b + GUARD + sa + k;
                        *y = up ? (unsigned char)(*x + 1) : (unsigned char)(*x - 1);
                        got = jx_probe_memcmp(buf_a + GUARD + da, buf_b + GUARD + sa, n);
                        want = memcmp(buf_a + GUARD + da, buf_b + GUARD + sa, n);
                        cases++;
                        if (!agrees(got, want)) {
                            fail("memcmp diff", n, da, sa * 100 + k * 2 + (unsigned long)up);
                        }
                    }
                }
            }
        }
    }
}

static void check_strlen(void)
{
    for (unsigned long n = 0; n <= 96; n++) {
        for (unsigned long da = 0; da <= 16; da++) {
            prepare(n, (unsigned)(n * 23 + da));
            unsigned char *s = buf_a + GUARD + da;
            s[n] = 0;
            unsigned long got = jx_probe_strlen((const char *)s);
            unsigned long want = strlen((const char *)s);
            cases++;
            if (got != want) {
                fail("strlen", n, da, got * 100000 + want);
            }
        }
    }
    /* A long run, so the word loop iterates past one block. */
    static unsigned char big[4096];
    for (unsigned long n = 1000; n < 4000; n += 137) {
        seed(big, n + 1, (unsigned)n);
        big[n] = 0;
        unsigned long got = jx_probe_strlen((const char *)big);
        unsigned long want = strlen((const char *)big);
        cases++;
        if (got != want) {
            fail("strlen long", n, 0, got * 100000 + want);
        }
    }
}

int main(void)
{
    check_memset();
    check_memcpy();
    check_memmove();
    check_memcmp();
    check_strlen();
    if (failures != 0) {
        printf("PROBE FAILED: %d failures over %ld cases\n", failures, cases);
        return 1;
    }
    printf("PROBE OK: %ld cases\n", cases);
    return 0;
}
"#;

/// **The support TU's libc primitives agree with the host libc.**
///
/// A decliner can be checked for presence; an implementation has to be
/// checked for *correctness*, because a wrong answer here is a wrong answer
/// in every artifact that links it. The probe compiles the support TU's own
/// source — with the five names renamed so the probe and the host libc's
/// definitions coexist — and runs both over the same buffers: every length
/// 0–96, every destination and source alignment, guard zones on both sides,
/// overlapping placements for `memmove`, a difference at every position for
/// `memcmp`, and long runs for `strlen`.
///
/// The compile uses the production flag set, so the probe also proves the
/// TU stays freestanding under it: `-fno-builtin` and
/// `-fno-tree-loop-distribute-patterns` are what stop the compiler from
/// turning the byte loops back into calls to the symbols being defined.
#[test]
fn the_support_tus_libc_primitives_match_the_host_libc() {
    let dir = std::path::PathBuf::from(scratch("libc_probe", "d"));
    std::fs::create_dir_all(&dir).unwrap();

    // The support TU's own source, under the fixed name production uses.
    let support = dir.join("jx_rt_support.c");
    std::fs::write(&support, jx_ir::backend::elf::RUNTIME_SUPPORT_SHIM_SOURCE).unwrap();

    // Renamed so the probe and the host libc's definitions coexist.
    let mut defs: Vec<String> = Vec::new();
    for (name, probe) in LIBC_PRIMITIVES {
        defs.push(format!("-D{name}={probe}"));
    }
    let compile = std::process::Command::new("cc")
        .args([
            "-ffreestanding",
            "-fno-stack-protector",
            "-fno-builtin",
            "-fno-tree-loop-distribute-patterns",
            "-nostdlib",
            "-fPIC",
            "-fvisibility=hidden",
            "-c",
        ])
        .args(&defs)
        .arg("jx_rt_support.c")
        .arg("-o")
        .arg("probe_support.o")
        .current_dir(&dir)
        .output()
        .expect("cc must run for the support TU");
    assert!(
        compile.status.success(),
        "the support TU failed to compile: {}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let probe = dir.join("probe.c");
    std::fs::write(&probe, LIBC_PROBE_SOURCE).unwrap();
    let exe = dir.join("probe");
    let link = std::process::Command::new("cc")
        .args(["-O2", "-o", "probe", "probe.c", "probe_support.o"])
        .current_dir(&dir)
        .output()
        .expect("cc must run for the probe");
    assert!(
        link.status.success(),
        "the probe failed to link: {}",
        String::from_utf8_lossy(&link.stderr)
    );

    let out = run(exe.to_str().unwrap(), &[]);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(out.code, 0, "the probe failed: {}", out.stdout);
    assert!(
        out.stdout.starts_with("PROBE OK"),
        "the probe did not pass: {}",
        out.stdout
    );
    assert!(
        out.stdout.contains("cases"),
        "the probe ran no cases: {}",
        out.stdout
    );
}
