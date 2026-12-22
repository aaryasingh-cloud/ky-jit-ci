function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
function typeError(f){var threw=false;try{f();}catch(e){threw=e instanceof TypeError;}eq(threw,true);}
var log=[],t={a:1,b:2};Object.defineProperty(t,"a",{configurable:false});
var inner=new Proxy(t,{
 isExtensible(t){log.push("ext");return Reflect.isExtensible(t);},
 ownKeys(t){log.push("targetKeys");return Reflect.ownKeys(t);},
 getOwnPropertyDescriptor(t,k){log.push(k);return Reflect.getOwnPropertyDescriptor(t,k);}
});
var outer=new Proxy(inner,{ownKeys(){log.push("outer");return ["b","a"];}});
eq(Reflect.ownKeys(outer).join(","),"b,a");eq(log.join(","),"outer,ext,targetKeys,a,b");
log=[];typeError(function(){Reflect.ownKeys(new Proxy(inner,{ownKeys(){return ["b"];}}));});eq(log.join(","),"ext,targetKeys,a,b");
var s=Symbol("s");typeError(function(){Reflect.ownKeys(new Proxy({}, {ownKeys(){return [s,s];}}));});
var q=new Proxy({},{ownKeys(){return [Symbol("same"),Symbol("same")];}});eq(Reflect.ownKeys(q).length,2);
var keyResult=new Proxy({length:2,0:"one",1:"two"}, {get(t,k){return t[k];}});
eq(Reflect.ownKeys(new Proxy({}, {ownKeys(){return keyResult;}})).join(","),"one,two");
var p=new Proxy({a:1,b:2},{ownKeys(){return ["b","a"];},getOwnPropertyDescriptor(t,k){return {value:1,enumerable:k==="b",configurable:true};}});
eq(Object.keys(p).join(","),"b");eq(Object.getOwnPropertyNames(p).join(","),"b,a");
print("PASS");
