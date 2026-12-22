use jx_ir::vm::source::run_source;
use jx_ir::runtime::value::Value;
#[test]
fn foreach_length_snapshot_holes_getters_and_nested_calls(){
    let s=r#"
        var a=[1,,3], seen=[], ctx={};
        Object.defineProperty(a,"1",{configurable:true,get:function(){return 2;}});
        a.forEach(function(v,i,o){
            if(o!==a || this!==ctx)throw "receiver";
            seen.push(v);
            if(i===0)a.push(4);
            if(i===1)delete a[2];
        },ctx);
        if(seen.join(",")!=="1,2")return false;
        var count=0, o={0:7,get length(){count++;return 2;}};
        Array.prototype.forEach.call(o,function(v,i,owner){
            if(owner!==o||v!==7||i!==0)throw "generic";
            [8,9].forEach(function(x){seen.push(x);});
        });
        if(count!==1||seen.join(",")!=="1,2,8,9")return false;
        var marker={},caught=false;
        try{[1].forEach(function(){throw marker;});}catch(e){caught=e===marker;}
        return caught;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}

#[test]
fn foreach_length_coercion_order_and_abrupt_completion(){
    let s=r#"
        var log=[],o={0:9,length:{valueOf:function(){log.push("valueOf");return {};},toString:function(){log.push("toString");return "1";}}};
        Array.prototype.forEach.call(o,function(v){log.push(v);});
        if(log.join(",")!=="valueOf,toString,9")return false;
        var bad={length:{valueOf:function(){log.push("bad1");return {};},toString:function(){log.push("bad2");return {};}}};
        var caught=false;
        try{Array.prototype.forEach.call(bad,function(){throw "unexpected";});}catch(e){caught=e instanceof TypeError;}
        if(!caught||log.join(",")!=="valueOf,toString,9,bad1,bad2")return false;
        var x={0:4,length:{[Symbol.toPrimitive]:function(hint){if(hint!=="number")throw "hint";return 1;}}};
        var sum=0;Array.prototype.forEach.call(x,function(v){sum+=v;});
        return sum===4;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}

#[test]
fn array_predicates_holes_order_and_short_circuit(){
    let s=r#"
        var a=[1,,3,4],log=[];
        if(!a.some(function(v,i){log.push(i);return v===3;})||log.join(",")!=="0,2")return false;
        log=[];
        if(a.every(function(v,i){log.push(i);return v<3;})||log.join(",")!=="0,2")return false;
        log=[];
        if(a.findIndex(function(v,i){log.push(i);return v===undefined;})!==1||log.join(",")!=="0,1")return false;
        log=[];
        if(a.findLast(function(v,i){log.push(i);return v===3;})!==3||log.join(",")!=="3,2")return false;
        if(a.findLastIndex(function(v){return v===undefined;})!==1)return false;
        var obj={}; if([obj].find(function(){return true;})!==obj)return false;
        return [].every(function(){throw "unreachable";}) && ![].some(function(){throw "unreachable";})
            && [].findIndex(function(){})===-1 && [].find(function(){})===undefined;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}

#[test]
fn reduce_seed_presence_reverse_mutation_and_accumulator_identity(){
    let s=r#"
        var a=[,2,,4],log=[];
        var result=a.reduce(function(acc,v,i,o){
            "use strict";
            if(this!==undefined || arguments.length!==4 || o!==a)throw "callback";
            log.push(i);return acc+v;
        });
        if(result!==6||log.join(",")!=="3")return false;
        log=[];
        var b=a.reduceRight(function(acc,v,i){log.push(i);return acc-v;},10);
        if(b!==4||log.join(",")!=="3,1")return false;
        var n=0;
        if([2].reduce(function(acc,v){n++;return acc===undefined?v:0;},undefined)!==2||n!==1)return false;
        var seed={sum:0};
        if(a.reduce(function(acc,v){acc.sum+=v;return acc;},seed)!==seed||seed.sum!==6)return false;
        var caught=false;
        try{Array(3).reduce(function(){throw "unreachable";});}catch(e){caught=e instanceof TypeError;}
        if(!caught)return false;
        var c=[1,2,3];
        return c.reduce(function(acc,v,i){if(i===0){delete c[1];c.push(9);}return acc+v;},0)===4;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}

#[test]
fn string_exotic_receiver_properties_and_utf16(){
    let s=r#"
        var seen=[], boxed;
        Array.prototype.forEach.call("A😀",function(v,i,o){
            if(!(o instanceof String)||o.length!==3||o[i]!==v)throw "receiver";
            boxed=o;seen.push(v.charCodeAt(0));
        });
        if(seen.join(",")!=="65,55357,56832"||Object.keys(boxed).join(",")!=="0,1,2")return false;
        var d=Object.getOwnPropertyDescriptor(boxed,"1");
        if(d.value.charCodeAt(0)!==55357||d.writable||!d.enumerable||d.configurable)return false;
        var l=Object.getOwnPropertyDescriptor(boxed,"length");
        if(l.value!==3||l.writable||l.enumerable||l.configurable)return false;
        if(delete boxed[0])return false;
        var caught=false;
        try{Object.defineProperty(boxed,"0",{value:"B"});}catch(e){caught=e instanceof TypeError;}
        if(!caught)return false;
        Object.defineProperty(boxed,"0",{value:"A"});
        boxed[0]="B";
        boxed.extra=7;
        return boxed[0]==="A"&&boxed.extra===7&&boxed[1].charCodeAt(0)===55357;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}

#[test]
fn map_filter_species_order_holes_and_data_properties(){
    let s=r#"
        var a=[1,,3], log=[], out;
        function Species(n){log.push("ctor:"+n);out=this;}
        Object.defineProperty(Species.prototype,"0",{set:function(){throw "inherited setter";}});
        var holder={};
        Object.defineProperty(holder,Symbol.species,{get:function(){log.push("species");return Species;}});
        Object.defineProperty(a,"constructor",{get:function(){log.push("constructor");return holder;}});
        var r=a.map(function(v,i){log.push("map:"+i);return v*2;});
        if(r!==out||r[0]!==2||r[2]!==6||1 in r||log.join(",")!=="constructor,species,ctor:3,map:0,map:2")return false;
        var d=Object.getOwnPropertyDescriptor(r,"0");
        if(!d.writable||!d.enumerable||!d.configurable)return false;
        log=[];
        var f=a.filter(function(v,i){log.push("filter:"+i);return v>1;});
        if(f!==out||f[0]!==3||1 in f||log.join(",")!=="constructor,species,ctor:0,filter:0,filter:2")return false;
        var p=[2,,4].map(function(v){return v+1;});
        if(p.length!==3||p[0]!==3||p[2]!==5||1 in p)return false;
        var o={0:2,2:5,length:3,constructor:7};
        var q=Array.prototype.filter.call(o,function(v){return v>2;});
        if(q.length!==1||q[0]!==5)return false;
        var b=[1], marker={},caught=false;
        Object.defineProperty(b,"constructor",{get:function(){throw marker;}});
        try{b.map(function(){throw "unexpected callback";});}catch(e){caught=e===marker;}
        return caught;
    "#;
    assert_eq!(run_source(s).unwrap(),Value::Bool(true));
}
