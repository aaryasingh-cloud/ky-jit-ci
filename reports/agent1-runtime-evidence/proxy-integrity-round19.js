function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var t={a:1,b:2},log=[];
var p=new Proxy(t,{
 preventExtensions(t){log.push("prevent");return Reflect.preventExtensions(t);},
 ownKeys(t){log.push("keys");return ["b","a"];},
 getOwnPropertyDescriptor(t,k){log.push("get:"+k);return Reflect.getOwnPropertyDescriptor(t,k);},
 defineProperty(t,k,d){log.push("define:"+k);return Reflect.defineProperty(t,k,d);},
 isExtensible(t){log.push("ext");return Reflect.isExtensible(t);}
});
eq(Object.seal(p),p);eq(log.join(","),"prevent,keys,define:b,define:a");eq(Object.isSealed(t),true);eq(Object.isFrozen(t),false);
log=[];eq(Object.isSealed(p),true);eq(log.join(","),"ext,keys,get:b,get:a");
log=[];eq(Object.freeze(p),p);eq(log.join(","),"prevent,keys,get:b,define:b,get:a,define:a");eq(Object.isFrozen(t),true);
log=[];eq(Object.isFrozen(p),true);eq(log.join(","),"ext,keys,get:b,get:a");
var token={},caught=false;try{Object.freeze(new Proxy({},{preventExtensions(){throw token;}}));}catch(e){eq(e,token);caught=true;}eq(caught,true);
var rejected=new Proxy({}, {preventExtensions(){return false;}});caught=false;try{Object.seal(rejected);}catch(e){caught=e instanceof TypeError;}eq(caught,true);
var fresh=new Proxy({}, {ownKeys(){throw token;}});eq(Object.isFrozen(fresh),false);
print("PASS");
