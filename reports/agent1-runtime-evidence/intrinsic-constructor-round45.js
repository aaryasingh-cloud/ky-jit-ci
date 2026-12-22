function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
eq(Function.constructor,Function);eq(Object.isExtensible(Function.constructor),true);
eq(Object.constructor,Function);eq(Math.abs.constructor,Function);
var p=Function.prototype,d=Object.getOwnPropertyDescriptor(p,"constructor");
var receiver={};
Object.defineProperty(p,"constructor",{get:function(){return this;},configurable:true});
eq(Function.constructor,Function);eq(Reflect.get(Function,"constructor",receiver),receiver);
Object.defineProperty(p,"constructor",d);
eq(Function.constructor,Function);
print("PASS");
