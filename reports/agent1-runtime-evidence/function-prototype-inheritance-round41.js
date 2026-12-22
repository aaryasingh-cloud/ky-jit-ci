function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
function f(x){return this.n+x;}
var p=Function.prototype;
Object.defineProperty(p,"prop",{value:1001,writable:true,enumerable:true,configurable:true});
var b=f.bind({n:4});
eq(b(3),7);eq(b.prop,1001);eq(b.hasOwnProperty("prop"),false);
b.prop=1002;eq(b.prop,1002);eq(p.prop,1001);
var seen=false;for(var k in b){if(k==="prop")seen=true;}eq(seen,true);
var value=5;
Object.defineProperty(p,"access",{get:function(){eq(this,b);return value;},set:function(v){eq(this,b);value=v;},configurable:true});
eq(b.access,5);b.access=8;eq(b.access,8);eq(b.hasOwnProperty("access"),false);
eq(b.call(null,3),7);
delete p.prop;delete p.access;
eq(f.bind({n:1})(2),3);
print("PASS");
