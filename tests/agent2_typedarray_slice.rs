use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn slice_and_subarray_species_and_tracking(){
    let s=r#"
        var b=new ArrayBuffer(8,{maxByteLength:16}), a=new Uint16Array(b);
        a[0]=10;a[1]=20;a[2]=30;a[3]=40;
        var c=a.slice(1,-1), d=a.subarray(1);
        if(c.length!==2||c[0]!==20||c[1]!==30||c.buffer===b||d.buffer!==b||d[0]!==20)return false;
        d[0]=50;if(a[1]!==50||c[0]!==20)return false;
        b.resize(12);if(d.length!==5)return false;
        var f=a.subarray(1,3);b.resize(16);if(f.length!==2)return false;
        var log=[], ctor={};
        Object.defineProperty(ctor,Symbol.species,{get:function(){log.push("species");return Uint32Array;}});
        a.constructor=ctor;
        var g=a.slice({valueOf:function(){log.push("start");return 1;}},{valueOf:function(){log.push("end");return 3;}});
        if(log.join(",")!=="start,end,species"||!(g instanceof Uint32Array)||g[0]!==50||g[1]!==30)return false;
        var bits=new Uint32Array([0x7fa12345,0x80000000]);
        var raw=new Float32Array(bits.buffer).slice();
        var check=new Uint32Array(raw.buffer);
        return check[0]===0x7fa12345&&check[1]===0x80000000;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
