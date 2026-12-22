use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn typed_callbacks_observe_live_elements_and_snapshot_length(){
    let s=r#"
        var b=new ArrayBuffer(3,{maxByteLength:8}), a=new Uint8Array(b), log=[];
        a[0]=1;a[1]=2;a[2]=3;
        Object.defineProperty(a,"length",{value:99});
        a.forEach(function(v,i,r){if(r!==a)throw "receiver";log.push(v);if(i===0)b.resize(1);});
        if(log.length!==3||log[0]!==1||log[1]!==undefined||log[2]!==undefined)return false;
        b.resize(3);a[1]=2;a[2]=3;
        if(!a.some(x=>x===2)||!a.every(x=>x>0)||a.findLast(x=>x<3)!==2)return false;
        if(a.findIndex(x=>x===3)!==2||a.findLastIndex(x=>x<3)!==1)return false;
        if(a.reduce((x,y)=>x+y)!==6||a.reduceRight((x,y)=>x*10+y)!==321)return false;
        var caught=false;try{new Uint8Array(0).reduce((x,y)=>x+y);}catch(e){caught=e instanceof TypeError;}
        if(!caught)return false;
        caught=false;try{Uint8Array.prototype.forEach.call([],()=>{});}catch(e){caught=e instanceof TypeError;}
        return caught;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
