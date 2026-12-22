use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn flatmap_one_level_species_holes_getters_and_mutation(){
    let s=r#"
        var nested=[9], src=[1,,3], log=[], inner=[,2,3];
        Object.defineProperty(inner,"0",{get:function(){log.push("get");delete inner[1];inner.push(4);return nested;}});
        var r=src.flatMap(function(v,i,o){
            if(o!==src)throw "receiver";
            log.push(i);
            return i===0?inner:v;
        });
        if(r.length!==3||r[0]!==nested||r[1]!==3||r[2]!==3||log.join(",")!=="0,get,2")return false;
        var made;
        function Species(n){if(n!==0)throw "length";made=this;}
        var a=[2];a.constructor={[Symbol.species]:Species};
        var b=a.flatMap(function(v){return [v,,v+1];});
        if(b!==made||b[0]!==2||b[1]!==3||"length" in b)return false;
        var spread={0:7,length:1,[Symbol.isConcatSpreadable]:true};
        if([0].flatMap(function(){return spread;})[0]!==spread)return false;
        var marker={},caught=false;
        try{[1].flatMap(function(){return [Object.defineProperty({},"x",{get:function(){throw marker;}}).x];});}catch(e){caught=e===marker;}
        return caught;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
