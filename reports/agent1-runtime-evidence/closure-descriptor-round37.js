function eq(a,b){if(a!==b)throw new Error("mismatch "+a+" vs "+b);}
function make(x){return function(y){return x+y;};}
var f=make(5);
Object.defineProperty(f,"foo",{value:12,configurable:false});
eq(f.foo,12);eq(Reflect.defineProperty(f,"foo",{value:11,configurable:true}),false);
var caught=false;try{Object.defineProperty(f,"foo",{value:11,configurable:true});}catch(e){eq(e instanceof TypeError,true);caught=true;}eq(caught,true);
eq(f.foo,12);
Object.defineProperty(f,"bar",{get:function(){eq(this,f);return this(7);},configurable:true});
eq(f.bar,12);eq(f(2),7);
Object.freeze(f);eq(Object.isFrozen(f),true);eq(Reflect.defineProperty(f,"bar",{configurable:true}),false);
eq(f(10),15);
print("PASS");
