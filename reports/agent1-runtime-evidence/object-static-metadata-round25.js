function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var f=Object.seal;
eq(f.name,"seal");eq(f.length,1);
var d=Object.getOwnPropertyDescriptor(f,"name");
eq(d.value,"seal");eq(d.writable,false);eq(d.enumerable,false);eq(d.configurable,true);
var caught=false;try{(function(){"use strict";f.name="other";})();}catch(e){caught=e instanceof TypeError;}eq(caught,true);
eq(delete f.name,true);eq(Object.getOwnPropertyDescriptor(f,"name"),undefined);eq(f.name,"");
eq(delete f.length,true);eq(Object.getOwnPropertyDescriptor(f,"length"),undefined);eq(f.length,0);
eq(Object.freeze.name,"freeze");eq(Object.freeze.length,1);
print("PASS");
