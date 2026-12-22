function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var a=[1,2,3], calls=0;
var v={valueOf(){calls++;eq(this,v);return 2;}};
a.length=v;eq(calls,2);eq(a.length,2);
a["length"]=new Number(1);eq(a.length,1);
a.length=new Boolean(false);eq(a.length,0);
a.length=new String("3");eq(a.length,3);
var marker={};calls=0;v={valueOf(){if(++calls===2)throw marker;return 1;}};
var caught=false;try{a.length=v;}catch(e){eq(e,marker);caught=true;}
eq(caught,true);eq(a.length,3);eq(calls,2);
a=[1,2,3];calls=0;
v={[Symbol.toPrimitive](hint){eq(hint,"number");calls++;Object.defineProperty(a,"length",{writable:false});return 0;}};
caught=false;try{(function(){"use strict";a.length=v;})();}catch(e){eq(e instanceof TypeError,true);caught=true;}
eq(caught,true);eq(calls,2);eq(a.length,3);
a=[1,2,3];calls=0;
eq(Reflect.set(a,"length",v),false);eq(calls,2);eq(a.length,3);
calls=0;eq(Reflect.set(a,"length",v),false);eq(calls,0);
print("PASS");
