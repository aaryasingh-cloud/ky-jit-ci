function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var saved=Object.getPrototypeOf,define=Object.defineProperty;
var desc=Object.getOwnPropertyDescriptor(Object,"getPrototypeOf");
eq(desc.value,saved);eq(desc.writable,true);eq(desc.enumerable,false);eq(desc.configurable,true);
Object.getPrototypeOf=function(){return 42;};eq(Object.getPrototypeOf({}),42);
eq(delete Object.getPrototypeOf,true);eq(Object.getPrototypeOf,undefined);
define(Object,"getPrototypeOf",desc);eq(Object.getPrototypeOf,saved);
eq(Object.getPrototypeOf({}),Object.prototype);
print("PASS");
