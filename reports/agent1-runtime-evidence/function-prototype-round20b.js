function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
function f(){}
var d=Object.getOwnPropertyDescriptor(f,"prototype");
eq(d.writable,true);eq(d.enumerable,false);eq(d.configurable,false);eq(Object.keys(f).length,0);
d=Object.getOwnPropertyDescriptor(f.prototype,"constructor");
eq(d.value,f);eq(d.writable,true);eq(d.enumerable,false);eq(d.configurable,true);
f.prototype={x:1};eq((new f()).x,1);eq(Reflect.deleteProperty(f,"prototype"),false);
var g=function*(){};d=Object.getOwnPropertyDescriptor(g,"prototype");eq(d.enumerable,false);eq(d.configurable,false);
print("PASS");
