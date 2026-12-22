function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var o={p:42},s="receiver";
eq(Reflect.set(o,"p",43,s),false);eq(o.p,42);eq(s.hasOwnProperty("p"),false);
eq(s.hasOwnProperty("0"),true);eq(s.hasOwnProperty("length"),true);
eq(s.propertyIsEnumerable("0"),true);eq(s.propertyIsEnumerable("length"),false);
eq((42).hasOwnProperty("p"),false);eq(true.hasOwnProperty("p"),false);
Object.defineProperty(String.prototype,"testPrimitiveThis",{get:function(){"use strict";return this;},configurable:true});
eq(s.testPrimitiveThis,s);delete String.prototype.testPrimitiveThis;
print("PASS");
