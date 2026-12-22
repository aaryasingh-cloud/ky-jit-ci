// F34/F35 characterization: original unmodified Richards through the verified
// VM bytecode -> PC-SSA structural path. No native execution claims here.
use jx_ir::frontend;
use jx_ir::lower::semantic_to_bytecode::BytecodeLowerer;
use jx_ir::lower::bytecode_to_pcssa::{build_all_views, raw_op_count};
use jx_ir::vm::verify::verify_module;

#[test]
fn original_richards_functions_reach_verified_pcssa() {
    let src = include_str!("../bench/richards.js");
    let ast = frontend::parse(src).expect("original Richards syntax must parse");
    let lowered = BytecodeLowerer::lower_program(&ast).expect("original Richards must lower to VM bytecode");
    verify_module(&lowered.module).expect("VM module verification");
    let views = build_all_views(&lowered.module).expect("PC-SSA verified structural lowering");
    assert_eq!(views.len(), lowered.module.functions.len());
    assert!(views.len() > 4, "Richards should contain several functions");
    for view in &views {
        assert_eq!(raw_op_count(&view.view), 0, "no unproven machine operation");
    }
}

#[test]
fn exceptional_verification_preserves_origin_and_rejects_corrupt_handler() {
    use jx_ir::lower::bytecode_to_pcssa::verify_lowered;
    use jx_ir::ir::pcssa::ids::BlockId;
    let ast = frontend::parse("try { throw 42; } catch (e) { e; }").unwrap();
    let module = BytecodeLowerer::lower_program(&ast).unwrap().module;
    let mut views = build_all_views(&module).expect("covered throw must structurally lower");
    let entry = &mut views[module.entry as usize];
    verify_lowered(entry).expect("real exceptional origin must pass verifier");
    assert!(!entry.exceptional_edges.is_empty(), "real bytecode throw must have exceptional edge");
    entry.exceptional_edges[0].2 = BlockId(u32::MAX);
    let refusal = verify_lowered(entry).expect_err("corrupt handler identity cannot verify");
    assert!(refusal.contains("handler"), "unexpected verifier reason: {refusal}");
}

#[test]
fn f35_mixed_nullish_object_joins_keep_tagged_semantics() {
    use jx_ir::lower::bytecode_to_pcssa::{semantic_op_count, verify_lowered};
    use jx_ir::backend::mssa::MType;
    let ast=frontend::parse("function mix(o, n) { var link = null; if (n === 1) { link = undefined; } else if (n === 2) { link = o; } return link; } var object = {x: 42}; mix(object, 2);").expect("parse mixed join");
    let module=BytecodeLowerer::lower_program(&ast).expect("lower mixed join").module;
    let views=build_all_views(&module).expect("structurally verify tagged joins");
    assert_eq!(views.len(),module.functions.len());
    for v in &views {
        verify_lowered(v).expect("verify the exact exceptional/normal edges");
        assert_eq!(raw_op_count(&v.view),0,"null/undefined/object may not become unboxed machine operations");
        assert_eq!(v.view.ret_ty, MType::Ptr,"the tagged semantic return remains opaque");
        assert!(semantic_op_count(&v.view)>0);
    }
}

#[test]
fn f39_exact_bytecode_pc_metadata_cannot_be_synthesized_or_tampered() {
    use jx_ir::lower::bytecode_to_pcssa::verify_exact_bytecode_provenance;
    use jx_ir::vm::bytecode::Pc;
    let source="function f(x) { if (x) return 3; return 5; } f(1);";
    let module=BytecodeLowerer::lower_program(&frontend::parse(source).unwrap()).unwrap().module;
    let mut views=build_all_views(&module).expect("source mapping verified");
    let candidate=views.iter_mut().find(|v| !v.view.insts.is_empty()).expect("has instruction");
    let id=*candidate.bytecode_pc.keys().next().unwrap();
    let old=candidate.bytecode_pc[&id];
    candidate.bytecode_pc.insert(id,Pc::new(u32::MAX,0));
    let err=verify_exact_bytecode_provenance(&module,candidate).expect_err("invalid PC must refuse");
    assert!(err.contains("invalid PC"), "unexpected error: {err}");
    candidate.bytecode_pc.insert(id,old);
    verify_exact_bytecode_provenance(&module,candidate).expect("legitimate PC restored");
}
