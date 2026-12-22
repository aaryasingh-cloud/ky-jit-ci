function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
var a=(function(){return arguments;})(),v=1;
function get(){return v;}function set(x){v=x;}
Object.defineProperty(a,"0",{get:get,set:set,enumerable:true,configurable:false});
var d=Object.getOwnPropertyDescriptor(a,"0");
print(typeof d.get,typeof d.set,d.get===get,d.set===set,a[0]);
a[0]=42;print(v,a[0]);eq(v,42);eq(a[0],42);
var o={};Object.defineProperty(o,"0",{get:get,set:set,configurable:true});o[0]=43;eq(v,43);eq(o[0],43);
var f=()=>{};f.a=1;Object.defineProperty(f,"length",{enumerable:true});eq(Object.keys(f).join(","),"length,a");
print("PASS");
