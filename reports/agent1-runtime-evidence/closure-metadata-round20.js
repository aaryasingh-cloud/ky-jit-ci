function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
function f(a,b){return a+b;}
f.extra=3;
eq(Object.defineProperty(f,"length",{enumerable:true}),f);
eq(f.length,2);eq(Object.keys(f).join(","),"length,extra");eq(f(2,3),5);
var d=Object.getOwnPropertyDescriptor(f,"length");eq(d.writable,false);eq(d.enumerable,true);eq(d.configurable,true);
eq(Reflect.defineProperty(f,"name",{value:"changed"}),true);eq(f.name,"changed");
var calls=0;
Object.defineProperty(f,"length",{get(){calls++;return 1;},configurable:true});
eq(Reflect.apply(function(){return arguments.length;},null,f),1);eq(calls,1);
eq(Reflect.defineProperty(f,"length",{value:4,writable:false,enumerable:false,configurable:true}),true);eq(f.length,4);eq(f(3,4),7);
print("PASS");
