function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var f=Object.prototype.toString;
Object.prototype.extra=42;
eq(Object.prototype.toString,f);
delete Object.prototype.extra;
eq(Object.prototype.toString,f);
eq(f.call({}),"[object Object]");
eq(Object.getOwnPropertyDescriptor(Object.prototype,"toString").enumerable,false);
eq(Object.getOwnPropertyDescriptor(Object.prototype,"toString").writable,true);
eq(Object.getOwnPropertyDescriptor(Object.prototype,"toString").configurable,true);
eq(Object.prototype.hasOwnProperty("toString"),true);
print("PASS");
