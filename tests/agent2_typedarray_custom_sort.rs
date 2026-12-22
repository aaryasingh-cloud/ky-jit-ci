use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn stable_custom_sort_callbacks_and_detachment(){
    let s=r#"
        var a=new Int32Array([3,1,4,2,5]),calls=0;
        var r=a.toSorted(function(x,y){return {valueOf:function(){calls++;return y-x;}};});
        if(r[0]!==5||r[4]!==1||a[0]!==3||calls===0)return false;
        a.sort((x,y)=>(x%2)-(y%2));
        if(a[0]!==4||a[1]!==2||a[2]!==3||a[3]!==1||a[4]!==5)return false;
        var marker={},caught=false;
        try{a.sort(function(){throw marker;});}catch(e){caught=e===marker;}
        if(!caught||a[0]!==4)return false;
        var b=new ArrayBuffer(4,{maxByteLength:8}),v=new Uint8Array(b);
        v[0]=4;v[1]=3;v[2]=2;v[3]=1;
        var t=v.toSorted(function(x,y){if(!b.detached)b.transfer();return x-y;});
        if(!b.detached||t[0]!==1||t[3]!==4)return false;
        var g=new BigInt64Array([3n,1n,2n]);g.sort((x,y)=>x<y?-1:x>y?1:0);
        return g[0]===1n&&g[2]===3n;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
