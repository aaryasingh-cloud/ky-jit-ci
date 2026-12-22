function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var k="getPrototypeOf",o=Object, f=o[k];
eq(f,Object.getPrototypeOf);
var d=Object.getOwnPropertyDescriptor(o,k);eq(d.value,f);
o[k]="temporary";eq(o[k],"temporary");
o[k]=f;eq(o[k],f);
eq(delete o[k],true);eq(o[k],undefined);
Object.defineProperty(o,k,d);eq(o[k],f);
k="name";var x=Object.keys;eq(x[k],"keys");
x[k]="bad";eq(x[k],"keys");
var caught=false;try{(function(){"use strict";x[k]="bad";})();}catch(e){caught=e instanceof TypeError;}
eq(caught,true);
eq(x({a:1})[0],"a");print("PASS");
