function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var target={},log=[],p,child;
var h={set(t,k,v,r){eq(this,h);eq(t,target);eq(r,child);log.push(k);return Reflect.defineProperty(r,k,{value:v,writable:true,enumerable:true,configurable:true});}};
p=new Proxy(target,h);child=Object.create(p);
eq(Reflect.set(child,"x",42),true);eq(child.x,42);eq(Object.prototype.hasOwnProperty.call(child,"x"),true);eq(Object.prototype.hasOwnProperty.call(target,"x"),false);eq(log.join(","),"x");
var receiver={},seen;
var middle=Object.create(new Proxy({},{set(t,k,v,r){seen=r;return false;}}));
eq(Reflect.set(middle,"y",2,receiver),false);eq(seen,receiver);
var own=Object.create(new Proxy({},{set(){throw new Error("must not call");}}));
Object.defineProperty(own,"x",{value:1,writable:true,configurable:true});
eq(Reflect.set(own,"x",3),true);eq(own.x,3);
var marker={},caught=false;
var abrupt=Object.create(new Proxy({},{set(){throw marker;}}));
try{Reflect.set(abrupt,"x",1);}catch(e){eq(e,marker);caught=true;}eq(caught,true);
print("PASS");
