function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
function typeError(f){var threw=false;try{f();}catch(e){threw=e instanceof TypeError;}eq(threw,true);}
var t={x:1};var p=new Proxy(t,{});
eq(Reflect.getOwnPropertyDescriptor(p,"x").value,1);
eq(Reflect.defineProperty(p,"x",{value:2}),true);eq(t.x,2);
p.x=3;eq(t.x,3);p.y=4;eq(t.y,4);
var log=[],h={getOwnPropertyDescriptor(t,k){log.push(k);return {get value(){log.push("value");return 7;},configurable:true};}};
var q=new Proxy({},h);var d=Reflect.getOwnPropertyDescriptor(q,"z");eq(d.value,7);eq(d.writable,false);eq(d.enumerable,false);eq(d.configurable,true);eq(log.join(","),"z,value");
var f={};Object.defineProperty(f,"x",{value:1,writable:false,configurable:false});
typeError(function(){Reflect.getOwnPropertyDescriptor(new Proxy(f,{getOwnPropertyDescriptor(){return undefined;}}),"x");});
typeError(function(){Reflect.getOwnPropertyDescriptor(new Proxy(f,{getOwnPropertyDescriptor(){return {value:2};}}),"x");});
typeError(function(){Reflect.defineProperty(new Proxy(f,{defineProperty(){return true;}}),"x",{value:2});});
typeError(function(){Reflect.defineProperty(new Proxy({},{defineProperty(){return true;}}),"x",{configurable:false});});
var nt={};var seen;
var r=new Proxy(nt,{defineProperty(t,k,d){seen=d;d.configurable=false;return true;}});
eq(Reflect.defineProperty(r,"x",{value:3,configurable:true}),true);eq(seen.configurable,false);eq("x" in nt,false);
var inner=new Proxy({x:8},{});var outer=new Proxy(inner,{get(){return 9;}});
eq(Reflect.get(outer,"x"),9);
var token={},threw=false;try{Reflect.getOwnPropertyDescriptor(new Proxy({}, {getOwnPropertyDescriptor(){return {get value(){throw token;}};}}),"x");}catch(e){eq(e,token);threw=true;}eq(threw,true);
eq(Object.defineProperty(p,"z",{value:11}),p);eq(Object.getOwnPropertyDescriptor(p,"z").value,11);
print("PASS");
