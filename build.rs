// Build script for jx-ir.
//
// When the `llvm-backend` feature is enabled, inkwell is built with
// `llvm21-1-no-llvm-linking` (llvm-sys does not link LLVM itself, because its
// default link mode also requires libPolly, which is not installed here).
// Instead we link the system shared libLLVM directly and set an rpath so
// test binaries find it at runtime. Default (feature-off) builds are
// completely unaffected.
//
// NOTE: the system libLLVM-21 shipped on this image exports the per-target
// initializers (LLVMInitializeX86Target, ...) but not the C aggregator
// functions (LLVM_InitializeAllTargets, ...) that inkwell's
// Target::initialize_all() references. Those aggregators are compiled into a
// small shim (init_shim.o) that initializes the host (x86_64) target — the
// only target JX-Metal codegen emits for — so the link resolves.

fn emit_shim() {
    if std::env::var_os("CARGO_FEATURE_LLVM_BACKEND").is_none() {
        return;
    }
    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR");
    let shim_c = format!("{}/init_shim.c", out_dir);
    let shim_o = format!("{}/init_shim.o", out_dir);
    std::fs::write(
        &shim_c,
        /* The C target-initialization functions inkwell references
           (Target::initialize_all and Target::initialize_native). The system
           libLLVM-21 provides the per-target inits
           (LLVMInitializeX86Target, ...) but not these C wrappers, so we
           implement them here by initializing the host (x86_64) target — the
           only target JX-Metal codegen emits for. */
        r#"extern void LLVMInitializeX86Target(void);
extern void LLVMInitializeX86TargetInfo(void);
extern void LLVMInitializeX86TargetMC(void);
extern void LLVMInitializeX86AsmParser(void);
extern void LLVMInitializeX86AsmPrinter(void);
extern void LLVMInitializeX86Disassembler(void);

void LLVM_InitializeAllTargets(void)            { LLVMInitializeX86Target(); }
void LLVM_InitializeAllTargetInfos(void)        { LLVMInitializeX86TargetInfo(); }
void LLVM_InitializeAllTargetMCs(void)          { LLVMInitializeX86TargetMC(); }
void LLVM_InitializeAllAsmParsers(void)         { LLVMInitializeX86AsmParser(); }
void LLVM_InitializeAllAsmPrinters(void)        { LLVMInitializeX86AsmPrinter(); }
void LLVM_InitializeAllDisassemblers(void)      { LLVMInitializeX86Disassembler(); }

void LLVM_InitializeNativeTarget(void) {
    LLVMInitializeX86Target();
    LLVMInitializeX86TargetMC();
    LLVMInitializeX86AsmParser();
    LLVMInitializeX86AsmPrinter();
    LLVMInitializeX86Disassembler();
}
void LLVM_InitializeNativeAsmPrinter(void) { LLVMInitializeX86AsmPrinter(); }
void LLVM_InitializeNativeAsmParser(void)  { LLVMInitializeX86AsmParser(); }
void LLVM_InitializeNativeDisassembler(void) { LLVMInitializeX86Disassembler(); }
"#,
    )
    .expect("write init shim");
    let status = std::process::Command::new("cc")
        .arg("-c")
        .arg(&shim_c)
        .arg("-o")
        .arg(&shim_o)
        .status()
        .expect("run cc to compile init shim");
    assert!(status.success(), "init shim compilation failed");
    println!("cargo:rustc-link-arg={}", shim_o);
}

fn main() {
    if std::env::var_os("CARGO_FEATURE_LLVM_BACKEND").is_some() {
        // Allow overriding the LLVM prefix (defaults to the Debian/Ubuntu
        // llvm-21 package layout, where `llvm-config` is version 21).
        let prefix = std::env::var("JX_LLVM_PREFIX")
            .unwrap_or_else(|_| "/usr/lib/llvm-21".to_string());
        let libdir = format!("{}/lib", prefix);
        // Lib target: normal link directives.
        println!("cargo:rustc-link-search={}", libdir);
        println!("cargo:rustc-link-lib=dylib=LLVM-21");
        // All other target kinds (tests, bins, examples) get raw linker args,
        // because `rustc-link-lib` only propagates to the lib target.
        for kind in ["", "-bins", "-tests"] {
            println!("cargo:rustc-link-arg{}=-L{}", kind, libdir);
            println!("cargo:rustc-link-arg{}=-lLLVM-21", kind);
            println!("cargo:rustc-link-arg{}=-Wl,-rpath,{}", kind, libdir);
        }
        // Provide the missing LLVM C target-initialization aggregators.
        emit_shim();
    }
}
