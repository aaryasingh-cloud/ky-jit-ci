//! Driver-facing entry point: PC-SSA → JX-MSSA → Cranelift → installed image.
//!
//! This is the Cranelift twin of `backend::metal_dispatch::compile_via_llvm`.
//! It exists so that selecting the second backend is a **one-line change at
//! the call site** and nothing else: the same `PcssaFunctionView` goes in, the
//! same `NativeFunction` comes out, and every admission step the LLVM path
//! runs is run here too, in the same order.
//!
//! What is deliberately NOT repeated here: proof checking, guard emission and
//! the C4 machine-map coverage check all belong to the shared pipeline that
//! runs *before* a backend is chosen. This module consumes the same verified
//! MSSA the LLVM backend consumes — it never weakens a check to make a shape
//! compile.
//!
//! ```text
//! PcssaFunctionView → MssaBuilder::lower_function → CraneliftBuilder
//!   → CraneliftPipeline (ISA) → CraneliftEmitter → link_text_image
//!   → resolve externals → install_native_variant → patch rel32 → NativeFunction
//! ```

use std::sync::Arc;

use crate::artifact::cache::ArtifactCache;
use crate::artifact::format::{NativeVariant, TargetFeatures, UnwindInfo};
use crate::artifact::install::install_native_variant;
use crate::backend::cranelift::emit::{link_text_image, CraneliftEmitter};
use crate::backend::cranelift::pipeline::{CraneliftOptLevel, CraneliftPipeline};
use crate::backend::cranelift::CraneliftBuilder;
#[cfg(feature = "llvm-backend")]
use crate::backend::llvm::gc::TransferRecord;
use crate::backend::metal_dispatch::{
    default_target_features, metal_ledger_admit, native_exit_resume_pc,
    patch_externals_with_bridge, resolve_runtime_symbol, NativeAbiSig, NativeFunction,
    NativeScalar, ResolvedExternal,
};
use crate::backend::mssa::continuation::NativeExitIdentity;
use crate::backend::mssa::{FuncId, MInstId, MssaBuilder, PcssaFunctionView};
use std::collections::{BTreeMap, HashMap};

/// The installed size of every image this process compiled through
/// [`compile_via_cranelift`], keyed by func_id.
///
/// The Metal ledger (`backend::metal_dispatch`) owns the process-wide record,
/// and its `code_bytes` field is what an operator reads; this map is the
/// Cranelift installer's own mirror of the number it handed that ledger, so
/// the value can be asserted in-process without a subprocess. It is
/// diagnostic only — nothing in the engine reads it — and it grows by one
/// entry per compiled function, which is bounded by the program's own
/// function count.
static INSTALLED_CODE_BYTES: std::sync::Mutex<BTreeMap<u32, u64>> =
    std::sync::Mutex::new(BTreeMap::new());

/// The installed size recorded for `func_id`, in bytes.
///
/// `None` when this process has not compiled and installed `func_id` through
/// the Cranelift path. The value is the linked, installed image — the same
/// number [`compile_via_cranelift`] reports to the Metal ledger's `code_bytes`
/// field, and the same quantity the LLVM path records for its own rows.
pub fn installed_code_bytes(func_id: u32) -> Option<u64> {
    INSTALLED_CODE_BYTES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&func_id)
        .copied()
}

/// Report `func_id`'s installed image size to the Metal ledger, and mirror it
/// for [`installed_code_bytes`].
///
/// Called once per successful install, after the image is executable and its
/// external references are patched: a unit that never became callable records
/// nothing here, and the dispatcher's own wrapper records the decline instead.
/// The ledger's zero-size wrapper call that follows a successful compile never
/// erases a measured size, so this ordering is what makes a Cranelift row read
/// its real image size rather than zero.
fn record_installed_code_bytes(func_id: u32, bytes: u64) {
    metal_ledger_admit(func_id, bytes);
    INSTALLED_CODE_BYTES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(func_id, bytes);
}

/// Compile one PC-SSA function through the Cranelift backend and install it.
///
/// The returned [`NativeFunction`] carries the same fields the LLVM path
/// fills, so a dispatcher can hold either without knowing which backend
/// produced it. On any failure the unit is declined with a reason string and
/// nothing is installed — the caller falls back to the generic path.
pub fn compile_via_cranelift(
    func_id: u32,
    view: &PcssaFunctionView,
) -> Result<NativeFunction, String> {
    // PC-SSA → JX-MSSA. Identical input to the LLVM path.
    let mfunc = MssaBuilder::lower_function(view);
    let unwind = mfunc.build_unwind_info(FuncId(func_id));

    // JX-MSSA → Cranelift IR.
    let mut builder = CraneliftBuilder::new(&format!("jx_func_{func_id}"));
    // Native→VM transfer records, built by the same producer the LLVM path
    // uses (see [`build_transfer_records`]). An exit with a record hands its
    // continuation to the JX-VM; an exit without one keeps its generic runtime
    // trap, which is always correct.
    #[cfg(feature = "llvm-backend")]
    builder.set_transfer_records(build_transfer_records(
        &mfunc,
        func_id,
        exit_identity(func_id),
    ));
    #[cfg(not(feature = "llvm-backend"))]
    let _ = build_transfer_records(&mfunc, func_id, exit_identity(func_id));
    builder
        .build_function(&mfunc)
        .map_err(|e| format!("Cranelift IR build failed for func_id {func_id}: {e}"))?;

    // Admission, before any code is emitted:
    //   1. the Cranelift verifier is the backend's own structural check and
    //      runs on every function of the image;
    //   2. C4 state reconciliation — every MSSA value live at a safepoint
    //      must have a machine location.
    let pipeline = CraneliftPipeline::new(CraneliftOptLevel::Default)
        .map_err(|e| format!("Cranelift pipeline init failed: {e}"))?;
    let isa = pipeline
        .isa()
        .map_err(|e| format!("Cranelift ISA init failed: {e}"))?;
    builder
        .verify_with(&*isa)
        .map_err(|e| format!("Cranelift verifier failed for func_id {func_id}: {e}"))?;
    let stack_maps = builder.native_stack_maps(&mfunc);
    builder
        .verify_machine_map_coverage(&mfunc)
        .map_err(|e| format!("C4 machine-map coverage failed for func_id {func_id}: {e}"))?;

    // Optimized IR → relocatable object.
    let emitter = CraneliftEmitter::new(Arc::clone(&isa), &format!("jx_func_{func_id}"))
        .map_err(|e| format!("Cranelift emitter init failed: {e}"))?;
    let obj = emitter
        .compile(&builder, &mfunc)
        .map_err(|e| format!("Cranelift object emission failed for func_id {func_id}: {e}"))?;

    // Link into one flat executable image. The builder names the entry after
    // the MSSA entry block id, exactly as the LLVM builder does.
    let func_symbol = builder.entry_symbol().to_string();
    let linked = link_text_image(&obj.code, &func_symbol)
        .map_err(|e| format!("ELF link failed for func_id {func_id}: {e}"))?;

    // Resolve the image's external references against this process. A declared
    // runtime helper resolves through the in-process shim registry; anything
    // else falls through to the process symbol table. A symbol nothing defines
    // declines the unit: linking it would produce an image whose call lands on
    // address 0.
    let mut patches: Vec<ResolvedExternal> = Vec::with_capacity(linked.externals.len());
    let mut unresolved: Vec<String> = Vec::new();
    for ext in &linked.externals {
        match resolve_runtime_symbol(&ext.symbol) {
            Some(target) => patches.push(ResolvedExternal {
                offset: ext.offset,
                addend: ext.addend,
                target,
            }),
            None => unresolved.push(ext.symbol.clone()),
        }
    }
    if !unresolved.is_empty() {
        return Err(format!(
            "Cranelift function {func_id} requires unresolved runtime symbols: {unresolved:?}"
        ));
    }
    let text = linked.image;
    let entry_off = linked.entry;
    if entry_off as usize >= text.len() {
        return Err("Cranelift entry outside linked image".into());
    }

    // C-ABI signature for direct calls: only when every param and the return
    // are scalar i64/f64 — the same rule the LLVM path applies.
    let to_scalar = |t: crate::backend::mssa::MType| -> Option<NativeScalar> {
        match t {
            crate::backend::mssa::MType::I64 => Some(NativeScalar::I64),
            crate::backend::mssa::MType::F64 => Some(NativeScalar::F64),
            _ => None,
        }
    };
    let abi_sig = match to_scalar(mfunc.ret_ty) {
        Some(ret) => {
            let mut params = Vec::with_capacity(mfunc.params.len());
            let mut ok = true;
            for (_, ty) in &mfunc.params {
                match to_scalar(*ty) {
                    Some(p) => params.push(p),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                Some(NativeAbiSig { params, ret })
            } else {
                None
            }
        }
        None => None,
    };

    let variant_hash: [u8; 32] = blake3::hash(&text).into();

    // The artifact records which backend built it, so a variant selected at
    // load time is known to have been produced by a backend that is present.
    let mut target_features: TargetFeatures = default_target_features();
    target_features
        .features
        .extend(CraneliftPipeline::isa_features(&*isa));
    super::NativeBackend::Cranelift.apply_to(&mut target_features);

    let variant = NativeVariant {
        func_id,
        bytecode_hash: [0u8; 32],
        summary_hashes: Vec::new(),
        target_features: target_features.clone(),
        abi_fingerprint: variant_hash,
        code: text,
        relocations: Vec::new(),
        stack_maps,
        unwind_info: UnwindInfo {
            func_id,
            frame_size: unwind.frame_size,
            spill_map: unwind.spill_map.iter().map(|(k, v)| (k.0, *v)).collect(),
            gc_ref_offsets: unwind.gc_ref_offsets.clone(),
            continuation_links: unwind
                .continuation_links
                .iter()
                .map(|l| crate::artifact::format::ContinuationLink {
                    from_state: l.from_state.0,
                    to_state: l.to_state.0,
                    kind: match l.kind {
                        crate::backend::mssa::ContKind::Normal => {
                            crate::artifact::format::ContKind::Normal
                        }
                        crate::backend::mssa::ContKind::Exception => {
                            crate::artifact::format::ContKind::Exception
                        }
                        crate::backend::mssa::ContKind::Deopt => {
                            crate::artifact::format::ContKind::Deopt
                        }
                        crate::backend::mssa::ContKind::OsrEntry => {
                            crate::artifact::format::ContKind::OsrEntry
                        }
                        crate::backend::mssa::ContKind::OsrExit => {
                            crate::artifact::format::ContKind::OsrExit
                        }
                    },
                })
                .collect(),
        },
    };

    // W^X-install, then patch the PC-relative external references — their
    // displacements need the load address, which only exists now. Patching
    // happens before the entry point is handed back, so a failure installs
    // nothing callable.
    let cache = ArtifactCache::new(
        std::env::temp_dir().join(format!("jx-cl-dispatch-{func_id}-{}", std::process::id())),
    )
    .map_err(|e| format!("artifact cache init failed for func_id {func_id}: {e}"))?;
    let installed = install_native_variant(&variant, &cache).map_err(|e| {
        format!("failed to install compiled native variant for func_id {func_id}: {e}")
    })?;
    patch_externals_with_bridge(installed.code_ptr, installed.code_size, &patches).map_err(
        |e| format!("failed to patch runtime-helper references for func_id {func_id}: {e}"),
    )?;

    // The ledger's `code_bytes` for a Cranelift row is the linked, installed
    // image — the bytes this process is about to execute — exactly the
    // quantity the LLVM path records for its own rows. `installed.code_size`
    // is that length: installation copies the variant's code verbatim and
    // reports how much it copied. Recording here, after the patch succeeded,
    // means a unit that never became callable reports no size at all, and the
    // dispatcher's decline wrapper names the reason instead.
    record_installed_code_bytes(func_id, installed.code_size as u64);

    let entry_point = installed.code_ptr as usize + entry_off as usize;
    Ok(NativeFunction {
        func_id,
        variant_hash,
        entry_point,
        frame_size: unwind.frame_size as usize,
        unwind_info: Some(unwind),
        target_features,
        abi_sig,
    })
}

/// The identity a transfer out of `func_id` must carry, or `None` when it
/// cannot be established.
///
/// The only honest source is the published VM receiver:
/// [`NativeExitIdentity::establish`] reads the module's version and hash and
/// the heap's owner and relocation epoch, and the receiver's
/// `validate_native_vm_exit` recomputes every one of them. A record stamped
/// from anything else is a record the receiver refuses.
///
/// The Cranelift path cannot reach that source today.
/// `metal_dispatch::establish_exit_identity` is private to the module that owns
/// the receiver thread-local, and [`PcssaFunctionView`] — all
/// [`compile_via_cranelift`] is given — carries neither the module nor the
/// heap. So this answers `None`, and every exit keeps its generic runtime trap.
/// That is exactly the LLVM path's behaviour for an image compiled outside a
/// published receiver: fail-closed, never a wrong answer.
///
/// This is a seam rather than a stub. [`build_transfer_records`] is the real
/// producer and runs for real the moment an identity is establishable from
/// public ingredients; the lowering, the wire record and the receiver all
/// already exist and are shared with the LLVM backend.
fn exit_identity(_func_id: u32) -> Option<NativeExitIdentity> {
    None
}

/// Every native→VM transfer record for `mfunc`, keyed by the MSSA instruction
/// that leaves native code.
///
/// The Cranelift twin of `metal_dispatch::build_transfer_records`: the same
/// producer, over the same verified MSSA, producing the same wire records. The
/// two backends are not allowed to disagree about which exits transfer.
///
/// Every ingredient is checked, and any missing one produces an empty map: an
/// exit with no record keeps its generic runtime trap, which is always correct.
/// That is the whole admission rule — a transfer is emitted only when the
/// identity, the state map, the resume PC and the payload kinds are all
/// establishable, and never because emitting one would be convenient.
#[cfg(feature = "llvm-backend")]
pub fn build_transfer_records(
    mfunc: &crate::backend::mssa::MFunction,
    _func_id: u32,
    identity: Option<NativeExitIdentity>,
) -> HashMap<MInstId, TransferRecord> {
    use crate::backend::mssa::continuation::frame::FrameLayout;
    use crate::backend::mssa::continuation::{
        build_exit_state_table, exit_live_values_are_integer,
    };

    let mut records = HashMap::new();
    // 1. The resume PC. Without it the record would name a PC nobody derived
    //    from the bytecode, and the VM would resume the wrong instruction.
    let Some(base_pc) = native_exit_resume_pc() else {
        return records;
    };
    // 2. The identity. Without a published receiver there is no module and no
    //    heap to attest to.
    let Some(identity) = identity else {
        return records;
    };
    // 3. The state map, from the function's own frame layout and liveness.
    let layout = FrameLayout::new(mfunc);
    let table = build_exit_state_table(mfunc, &layout, base_pc);
    for (inst, map) in table.vm_transfer_exits() {
        // The payload gate: an integer word or a root handle transfers,
        // anything else (a float bit pattern, a vector) has no tag and would
        // be a guess on the receiver's side.
        if !exit_live_values_are_integer(mfunc, map) {
            continue;
        }
        if let Some(record) = TransferRecord::from_exit(map, Some(identity)) {
            records.insert(inst, record);
        }
    }
    records
}

/// The no-LLVM twin of [`build_transfer_records`].
///
/// The wire record lives in `backend::llvm::gc`, so without that feature there
/// is no record vocabulary to produce and every exit keeps its generic runtime
/// trap.
#[cfg(not(feature = "llvm-backend"))]
pub fn build_transfer_records(
    _mfunc: &crate::backend::mssa::MFunction,
    _func_id: u32,
    _identity: Option<NativeExitIdentity>,
) -> HashMap<MInstId, ()> {
    HashMap::new()
}
