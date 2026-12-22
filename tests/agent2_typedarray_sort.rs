use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn default_sort_numeric_order_and_exact_bits(){
    let s=r#"
        var a=new Int32Array([10,-3,2,0]);
        Object.defineProperty(a,"constructor",{get:function(){throw "species";}});
        var b=a.toSorted();
        if(b[0]!==-3||b[3]!==10||a[0]!==10||b.buffer===a.buffer)return false;
        if(a.sort()!==a||a[0]!==-3||a[2]!==2)return false;
        var g=new BigUint64Array([18446744073709551615n,9007199254740993n,9007199254740992n]);
        g.sort();if(g[0]!==9007199254740992n||g[1]!==9007199254740993n)return false;
        var raw=new Uint32Array([0x7fc12345,0,0x80000000,0x7fc23456,0xbf800000]);
        var f=new Float32Array(raw.buffer);
        f.sort();
        if(raw[0]!==0xbf800000||raw[1]!==0x80000000||raw[2]!==0||raw[3]!==0x7fc12345||raw[4]!==0x7fc23456)return false;
        var caught=false;try{a.sort(null);}catch(e){caught=e instanceof TypeError;}
        return caught;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
