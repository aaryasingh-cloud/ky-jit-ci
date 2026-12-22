use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn typedarray_real_prototype_links(){
    let s=r#"
        var a=new Uint8Array([1,2]), b=new Uint8Array(0);
        var T=Object.getPrototypeOf(Uint8Array);
        if(Object.getPrototypeOf(a)!==Uint8Array.prototype||Object.getPrototypeOf(b)!==Uint8Array.prototype)return false;
        if(Object.getPrototypeOf(Uint8Array.prototype)!==T.prototype||Object.getPrototypeOf(Int32Array)!==T)return false;
        if(a.constructor!==Uint8Array||a.BYTES_PER_ELEMENT!==1||new Float16Array(1).BYTES_PER_ELEMENT!==2)return false;
        return Object.getPrototypeOf(T.prototype)===Object.prototype;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
