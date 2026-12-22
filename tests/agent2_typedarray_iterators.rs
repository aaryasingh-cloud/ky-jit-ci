use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn live_iterator_kinds_and_exhaustion(){
    let s=r#"
       var b=new ArrayBuffer(2,{maxByteLength:8}), a=new Uint8Array(b);
       a[0]=6;a[1]=9;
       var keys=a.keys(), entries=a.entries(), values=a.values();
       if(keys.next().value!==0||keys.next().value!==1||!keys.next().done)return false;
       var pair=entries.next().value;
       if(pair[0]!==0||pair[1]!==6||values.next().value!==6)return false;
       b.resize(4);a[1]=7;a[2]=11;
       if(!keys.next().done||entries.next().value[1]!==7||values.next().value!==7||values.next().value!==11)return false;
       var fixed=new Uint8Array(b,0,4), iter=fixed.values();
       b.resize(1);var caught=false;try{iter.next();}catch(e){caught=e instanceof TypeError;}
       if(!caught)return false;
       b.resize(4);
       if(iter.next().done)return false;
       caught=false;try{Uint8Array.prototype.values.call({});}catch(e){caught=e instanceof TypeError;}
       return caught&&a[Symbol.iterator]===a.values;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
