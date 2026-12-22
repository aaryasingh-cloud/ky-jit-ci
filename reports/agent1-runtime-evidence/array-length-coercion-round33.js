function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var a=[1,2,3],calls=0;
var v={valueOf(){calls++;eq(this,v);return 2;}};
Object.defineProperty(a,"length",{value:v});eq(calls,2);eq(a.length,2);
calls=0;v={valueOf(){return ++calls;}};
var caught=false;try{Reflect.defineProperty(a,"length",{value:v});}catch(e){eq(e instanceof RangeError,true);caught=true;}
eq(caught,true);eq(calls,2);eq(a.length,2);
var marker={};calls=0;v={valueOf(){if(++calls===2)throw marker;return 1;}};
caught=false;try{Object.defineProperty(a,"length",{value:v});}catch(e){eq(e,marker);caught=true;}
eq(caught,true);eq(a.length,2);eq(calls,2);
calls=0;v={get [Symbol.toPrimitive](){calls++;return function(h){eq(h,"number");eq(this,v);return 1;};}};
eq(Reflect.defineProperty(a,"length",{value:v}),true);eq(calls,2);eq(a.length,1);
print("PASS");
