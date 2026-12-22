function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
function typeError(f){var threw=false;try{f();}catch(e){threw=e instanceof TypeError;}eq(threw,true);}
var a={};Object.defineProperty(a,"x",{value:1,writable:true,configurable:false});
typeError(function(){Reflect.getOwnPropertyDescriptor(new Proxy(a,{getOwnPropertyDescriptor(){return {value:1,writable:false,configurable:false};}}),"x");});
typeError(function(){Reflect.defineProperty(new Proxy(a,{defineProperty(){return true;}}),"x",{writable:false});});
var p=new Proxy(a,{defineProperty(t,k,d){return Reflect.defineProperty(t,k,d);}});
eq(Reflect.defineProperty(p,"x",{writable:false}),true);
eq(Reflect.getOwnPropertyDescriptor(p,"x").writable,false);
var closed={x:1};Object.preventExtensions(closed);
typeError(function(){Reflect.getOwnPropertyDescriptor(new Proxy(closed,{getOwnPropertyDescriptor(){return undefined;}}),"x");});
typeError(function(){Reflect.defineProperty(new Proxy(closed,{defineProperty(){return true;}}),"missing",{value:2});});
var log=[],target={};
var handler={defineProperty(t,k,d){log.push("trap");eq(d.value,3);eq(d.enumerable,true);eq(Object.prototype.hasOwnProperty.call(d,"writable"),false);return false;}};
var px=new Proxy(target,handler);
eq(Reflect.defineProperty(px,"v",{get enumerable(){log.push("enumerable");return true;},get value(){log.push("value");return 3;}}),false);
eq(log.join(","),"enumerable,value,trap");
typeError(function(){Object.defineProperty(px,"v",{value:3,enumerable:true});});
var token={};var thrown=false;try{Reflect.defineProperty(px,"v",{get value(){throw token;}});}catch(e){eq(e,token);thrown=true;}eq(thrown,true);
var ret={value:11};var q=new Proxy({}, {getOwnPropertyDescriptor(){return {configurable:true,get value(){for(var i=0;i<80000;i++){var z={n:i};}return ret;}};}});
eq(Reflect.getOwnPropertyDescriptor(q,"r").value,ret);
print("PASS");
